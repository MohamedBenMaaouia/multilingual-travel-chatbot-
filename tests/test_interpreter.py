"""UNIT TESTS - the Conversation Understanding call (src/pipeline/interpreter.py) and its node.

What Mistral is SHOWN (memory + evidence + message), how its answer is READ (only valid values survive), and what
happens when it FAILS (the bot goes on with the rules). Mistral itself is not called here: its real behaviour is
measured on the conversation set (python -m src.pipeline.evaluate_conversations) and in test_scenarios.py.
"""
import json
from types import SimpleNamespace

from src.labels import SUBCAT_TO_CAT
from src.pipeline import understanding
from src.pipeline.interpreter import FEW_SHOT, KINDS, build_messages, build_request, read_answer
from src.pipeline.state import Context
from src.run_utils import ROOT

from conftest import TODAY


def test_the_request_shows_memory_last_bot_message_evidence_and_message():
    state = {"text": "and in tozeur?", "topic": "weather", "slots": {"place": "Djerba", "place_kind": "city"},
             "pending": None, "last_results": [{"topic": "weather", "arguments": {"city": "Djerba"},
                                                "data": {"found": True}}],
             "history": [{"role": "user", "text": "weather in djerba?"}, {"role": "bot", "text": "Hot and sunny."},
                         {"role": "user", "text": "and in tozeur?"}],
             "places": [{"canonical": "Tozeur", "role": "location"}], "dates": [], "currencies": [], "counts": {},
             "airlines": []}
    assert build_request(state) == (
        "Memory: subject weather · known: place=Djerba · waiting for: nothing · last results: weather Djerba\n"
        "Bot's last message: Hot and sunny.\n"
        "Found in the message: places: Tozeur\n"
        "New message: and in tozeur?")


def test_an_empty_memory_is_said_plainly():
    state = {"text": "hello", "history": [{"role": "user", "text": "hello"}], "places": [], "dates": [],
             "currencies": [], "counts": {}, "airlines": []}
    assert build_request(state) == "Memory: nothing yet\nFound in the message: nothing\nNew message: hello"


def test_read_answer_keeps_only_valid_values():
    assert read_answer('{"kind": "follow_up", "subject": "weather"}') == \
        {"kind": "follow_up", "subject": "weather", "subject2": None}
    assert read_answer('{"kind": "off_topic", "subject": "none"}')["subject"] is None
    assert read_answer('{"kind": "follow_up", "subject": "cooking"}')["subject"] is None    # not one of ours
    assert read_answer('{"kind": "maybe", "subject": "weather"}') is None                 # unknown kind: unusable
    assert read_answer('{"kind": "follow') is None                                         # broken JSON


def test_few_shot_answers_are_valid_and_cover_every_kind():
    for _, answer in FEW_SHOT:
        assert answer["kind"] in KINDS and (answer["subject"] in SUBCAT_TO_CAT or answer["subject"] == "none")
    assert {a["kind"] for _, a in FEW_SHOT} == set(KINDS)
    messages = build_messages({"text": "x", "places": [], "dates": [], "currencies": [], "counts": {}, "airlines": []})
    assert len(messages) == 1 + 2 * len(FEW_SHOT) + 1


def test_few_shot_messages_are_not_taken_from_the_conversation_test_set():
    tested = {t["user"].lower() for line in open(ROOT / "data" / "challenge" / "conversations.jsonl", encoding="utf-8")
              for t in json.loads(line)["turns"]}
    shown = {example.split("New message: ")[1].lower() for example, _ in FEW_SHOT}
    assert not tested & shown


def runtime(mode="llm"):
    return SimpleNamespace(context=Context(today=TODAY, understanding=mode))


def test_the_node_writes_the_reading_and_travel_or_not(monkeypatch):
    monkeypatch.setattr(understanding, "interpret", lambda state, model: {"kind": "small_talk", "subject": None,
                                                                          "subject2": None, "raw": "", "seconds": 1.0})
    out = understanding.interpreter_node({"text": "merci"}, runtime())
    assert out["understood"]["kind"] == "small_talk" and out["is_travel"] is False


def test_when_mistral_fails_the_bot_goes_on_with_the_rules(monkeypatch):
    def down(state, model):
        raise ConnectionError("Ollama is down")
    monkeypatch.setattr(understanding, "interpret", down)
    out = understanding.interpreter_node({"text": "weather in jerba"}, runtime())
    assert out["understood"] is None and out["is_travel"] is None       # None: the Supervisor uses rules A / B / C


def test_rules_mode_calls_the_travel_filter_instead(monkeypatch):
    monkeypatch.setattr(understanding, "classify_travel", lambda text, model, version: {"is_travel": False})
    monkeypatch.setattr(understanding, "interpret", lambda *a: (_ for _ in ()).throw(AssertionError("not called")))
    out = understanding.interpreter_node({"text": "a cake recipe"}, runtime("rules"))
    assert out["understood"] is None and out["is_travel"] is False


def test_few_shot_messages_are_not_in_the_evaluation_sets():
    # v4 of the travel filter evaluation runs this call on val + the filter challenge set: it must not see them
    shown = {example.split("New message: ")[1].lower() for example, _ in FEW_SHOT}
    for path in ("data/processed/val.jsonl", "data/processed/test.jsonl", "data/challenge/travel_filter_challenge.jsonl"):
        texts = {json.loads(line)["text"].lower() for line in open(ROOT / path, encoding="utf-8")}
        assert not shown & texts, path
