"""UNIT TESTS - the 3 nodes that write the reply: Clarifier, Chat agent, Responder.

Mistral is replaced by small fakes (monkeypatch), so each test decides exactly what "Mistral" answers: a good
answer, an answer with an invented price, or a crash. That is how we test the SAFETY parts (numbers check,
fallbacks) without waiting for the real model, and without depending on what it happens to write today.
"""
from types import SimpleNamespace

import pytest

from src.pipeline import chat_agent, responder
from src.pipeline.clarifier import QUESTIONS, clarifier_node
from src.pipeline.responder import (allowed_numbers, data_card, date_words, numbers_in_reply, prepare_data,
                                    wrong_weekdays)
from src.pipeline.state import Context
from src.pipeline.supervisor import REQUIRED

from conftest import TODAY

RUNTIME = SimpleNamespace(context=Context(today=TODAY))


@pytest.fixture
def stream_events(monkeypatch):
    """Catch what a node sends to the app (the streamed words and the 'replace' orders) in a list."""
    events = []
    monkeypatch.setattr(chat_agent, "get_stream_writer", lambda: events.append)
    monkeypatch.setattr(responder, "get_stream_writer", lambda: events.append)
    return events


def mistral_says(monkeypatch, module, *pieces, crash=False):
    """Make the fake Mistral of `module` answer with these pieces (or crash like an Ollama failure)."""
    def fake(model, messages, **kwargs):
        fake.messages = messages
        if crash:
            raise ConnectionError("Ollama is down")
        yield from pieces
    monkeypatch.setattr(module, "chat_stream", fake)
    return fake


# ---------- Clarifier ----------

def test_clarifier_asks_in_the_conversation_language():
    out = clarifier_node({"pending": {"slot": "date", "times_asked": 1}, "conv_lang": "fr"})
    assert out["reply"] == "Pour quelle date ?"
    assert out["history"] == [{"role": "bot", "text": "Pour quelle date ?"}]


def test_clarifier_doubtful_place_question():
    out = clarifier_node({"pending": {"slot": "destination", "times_asked": 1, "doubtful": "sousee"},
                          "conv_lang": "fr"})
    assert out["reply"] == QUESTIONS["doubtful"]["fr"]


def test_every_required_slot_has_a_question_in_both_languages():
    needed = {slot for slots in REQUIRED.values() for slot in slots} | {"doubtful"}
    for slot in needed:
        assert set(QUESTIONS[slot]) == {"en", "fr"}, slot


# ---------- Chat agent ----------

def test_chat_agent_streams_mistral_reply(monkeypatch, stream_events):
    mistral_says(monkeypatch, chat_agent, "Bonjour ! ", "Comment puis-je vous aider ?")
    out = chat_agent.chat_agent_node({"text": "bonjour", "conv_lang": "fr", "lang_confidence": 0.9,
                                      "history": [{"role": "user", "text": "bonjour"}], "chat_kind": "small_talk"},
                                     RUNTIME)
    assert out["reply"] == "Bonjour ! Comment puis-je vous aider ?"
    assert stream_events == [{"token": "Bonjour ! "}, {"token": "Comment puis-je vous aider ?"}]


def test_chat_agent_falls_back_when_mistral_fails(monkeypatch, stream_events):
    mistral_says(monkeypatch, chat_agent, crash=True)
    out = chat_agent.chat_agent_node({"text": "merci", "conv_lang": "fr", "history": [], "chat_kind": "small_talk"},
                                     RUNTIME)
    assert out["reply"] == chat_agent.FALLBACK["fr"]
    assert stream_events == [{"replace": chat_agent.FALLBACK["fr"]}]


def test_chat_agent_never_lets_mistral_choose_the_language(monkeypatch, stream_events):
    fake = mistral_says(monkeypatch, chat_agent, "ok")             # first message, unsure detection
    chat_agent.chat_agent_node({"text": "hello", "conv_lang": "en", "lang_confidence": 0.72,
                                "history": [{"role": "user", "text": "hello"}], "chat_kind": "small_talk"}, RUNTIME)
    assert "Reply in English" in fake.messages[0]["content"]       # the Supervisor's choice, stated explicitly


def test_chat_agent_unclear_situation_is_told_to_mistral(monkeypatch, stream_events):
    fake = mistral_says(monkeypatch, chat_agent, "ok")
    chat_agent.chat_agent_node({"text": "what?", "conv_lang": "en", "history": [], "chat_kind": "unclear"}, RUNTIME)
    assert chat_agent.SITUATIONS["unclear"] in fake.messages[0]["content"]


@pytest.mark.parametrize("text, lang", [("give me a couscous recipe", "en"), ("qui est le maire de Lyon ?", "fr")])
def test_chat_agent_refuses_off_topic_with_the_template_without_mistral(monkeypatch, stream_events, text, lang):
    # Mistral used to say "I can only help with travel" and then write the recipe anyway
    mistral_says(monkeypatch, chat_agent, crash=True)                 # would fail the test if it were called
    out = chat_agent.chat_agent_node({"text": text, "conv_lang": lang, "history": [], "chat_kind": "off_topic"},
                                     RUNTIME)
    assert out["reply"] == chat_agent.REFUSAL[lang] and stream_events == []


@pytest.mark.parametrize("lang", ["en", "fr"])
def test_chat_agent_help_message_after_two_misunderstood_messages(monkeypatch, stream_events, lang):
    mistral_says(monkeypatch, chat_agent, crash=True)                 # fixed text: Mistral is not called
    out = chat_agent.chat_agent_node({"text": "the thing", "conv_lang": lang, "history": [], "chat_kind": "help"},
                                     RUNTIME)
    assert out["reply"] == chat_agent.HELP[lang] and out["reply"].count("\n- ") == 5


@pytest.mark.parametrize("text, small_talk", [
    ("hello", True), ("merci beaucoup !", True), ("good morning, how are you?", True), ("au revoir, bonne journée", True),
    ("see you later", True), ("tu peux m'aider ?", True),
    ("give me a couscous recipe", False), ("hello, can you give me a cake recipe please", False),   # 7+ words
    ("who won the match yesterday?", False), ("comment ouvrir un compte bancaire en ligne ?", False),
])
def test_small_talk_detection(text, small_talk):
    assert chat_agent.is_small_talk(text) == small_talk


def test_no_off_topic_training_message_counts_as_small_talk():
    import json
    from src.run_utils import ROOT
    other = [json.loads(line)["text"] for split in ("train", "val")
             for line in open(ROOT / "data" / "processed" / f"{split}.jsonl", encoding="utf-8")
             if not json.loads(line)["is_travel"]]
    assert [t for t in other if chat_agent.is_small_talk(t)] == ["Hey, are you there?"]    # the only real greeting


# ---------- Responder: the numbers check ----------

@pytest.mark.parametrize("reply, numbers", [
    ("No price yet, sorry.", set()),
    ("415 TND", {415.0}),
    ("165dt", {165.0}),                                   # digits stuck to letters after them = still a number
    ("a 5km walk at 3pm", {5.0, 3.0}),                    # single digits stuck to letters are numbers too
    ("flight TU721", set()),                              # digits glued to letters BEFORE them = a code
    ("1,285 TND", {1285.0}),                              # thousands separator
    ("min. 30,000 EUR", {30000.0}),
    ("3.4 dinars", {3.4}),
])
def test_numbers_in_reply(reply, numbers):
    assert numbers_in_reply(reply) == numbers


def test_allowed_numbers_include_data_dates_and_list_sizes():
    allowed = allowed_numbers({"date": "2026-11-27", "flights": [{"price_tnd": 415}, {"price_tnd": 555}]})
    assert {2026.0, 11.0, 27.0, 415.0, 555.0, 2.0} <= allowed


RESULT = {"topic": "flight_search", "tool": "search_flights",
          "arguments": {"origin": "Tunis", "destination": "Paris", "date": "2026-11-27"},
          "defaults_used": {"origin": "Tunis"},
          "data": {"origin": "Tunis", "destination": "Paris", "date": "2026-11-27", "found": True,
                   "flights": [{"airline": "Transavia", "departure": "19:40", "price_tnd": 415}]}}
STATE = {"conv_lang": "en", "results": [RESULT], "history": [{"role": "user", "text": "flights to paris friday?"}]}


def test_responder_keeps_a_correct_answer(monkeypatch, stream_events):
    mistral_says(monkeypatch, responder, "Transavia flies to Paris on November 27 at 19:40 for 415 TND.")
    out = responder.responder_node(STATE, RUNTIME)
    assert out["reply_checks"]["numbers_ok"] and out["reply_checks"]["source"] == "mistral"
    assert out["reply_checks"]["language_ok"]


def test_responder_replaces_an_answer_with_an_invented_price(monkeypatch, stream_events):
    mistral_says(monkeypatch, responder, "Transavia flies to Paris for 399 TND.")       # 399 is not in the data
    out = responder.responder_node(STATE, RUNTIME)
    assert out["reply_checks"]["invented_numbers"] == [399.0]
    assert out["reply"] == data_card(prepare_data(RESULT), "en", TODAY)
    assert stream_events[-1] == {"replace": out["reply"]}                              # the app swaps the text


def test_responder_falls_back_to_the_data_card_when_mistral_fails(monkeypatch, stream_events):
    mistral_says(monkeypatch, responder, crash=True)
    out = responder.responder_node({**STATE, "conv_lang": "fr"}, RUNTIME)
    assert out["reply"].startswith("Voici ce que j'ai trouvé :")
    assert out["reply_checks"]["source"] == "fallback (ConnectionError)"


def test_responder_sends_defaults_and_data_to_mistral(monkeypatch, stream_events):
    fake = mistral_says(monkeypatch, responder, "ok")
    responder.responder_node(STATE, RUNTIME)
    request = fake.messages[-1]["content"]
    assert 'DEFAULTS: {"origin": "Tunis"}' in request and '"price_tnd": 415' in request
    assert 'REQUEST: {"subject": "flight_search", "origin": "Tunis", "destination": "Paris"' in request
    assert 'DATES: {"2026-11-27": "Friday, November 27"}' in request              # written by code, not Mistral


def test_responder_request_after_a_follow_up(monkeypatch, stream_events):
    # Mistral must not see the previous question: it used to answer both (Djerba AND Tozeur)
    fake = mistral_says(monkeypatch, responder, "ok")
    history = [{"role": "user", "text": "what's the weather in djerba in july?"}, {"role": "bot", "text": "..."},
               {"role": "user", "text": "and in tozeur?"}]
    result = {"topic": "weather", "tool": "get_weather", "arguments": {"city": "Tozeur", "date": "2027-07-15"},
              "defaults_used": {}, "data": {"found": True, "city": "Tozeur", "temp_min": 26, "temp_max": 41}}
    responder.responder_node({"conv_lang": "en", "results": [result], "history": history}, RUNTIME)
    request = fake.messages[-1]["content"]
    assert request.startswith("Latest message: and in tozeur?\n") and "djerba" not in request.lower()


# ---------- Responder: preparing the data and the data card ----------

def test_prepare_data_keeps_5_hotels_and_drops_facilities_unless_asked():
    hotels = [{"name": f"H{i}", "price_per_night_tnd": 100 + i, "facilities": ["wifi"]} for i in range(8)]
    result = {"topic": "hotel_search", "data": {"found": True, "hotels": hotels}}
    data = prepare_data(result)
    assert len(data["hotels"]) == 5 and "facilities" not in data["hotels"][0]
    assert "facilities" in prepare_data({**result, "topic": "hotel_facilities"})["hotels"][0]
    assert len(result["data"]["hotels"]) == 8                       # the expert's result itself is not changed


def test_data_card_not_found_in_french():
    card = data_card({"found": False, "reason": "no flight on this date"}, "fr")
    assert card == "Désolé, je n'ai rien trouvé :\nraison: no flight on this date"



# ---------- Responder: dates in words, the weekday check, two answers ----------

@pytest.mark.parametrize("iso, lang, month_only, words", [
    ("2026-11-27", "en", False, "Friday, November 27"),
    ("2026-11-27", "fr", False, "vendredi 27 novembre"),
    ("2026-12-01", "fr", False, "mardi 1er décembre"),
    ("2027-01-15", "en", False, "Friday, January 15, 2027"),          # another year: the year is written
    ("2027-07-01", "fr", True, "juillet 2027"),                       # climate: a monthly average
])
def test_date_words(iso, lang, month_only, words):
    assert date_words(iso, lang, TODAY, month_only) == words


def test_wrong_weekday_is_caught():
    dates = {"2026-11-27": "vendredi 27 novembre"}
    assert wrong_weekdays("Il y a 2 vols le samedi 27 novembre.", dates) == ["samedi"]
    assert wrong_weekdays("Il y a 2 vols le vendredi 27 novembre.", dates) == []
    assert wrong_weekdays("The market is open on Sundays.", {}, {"note": "market on Sunday"}) == []   # in the data


def test_responder_replaces_an_answer_with_a_wrong_weekday(monkeypatch, stream_events):
    mistral_says(monkeypatch, responder, "Transavia flies to Paris on Saturday, November 27 at 19:40 for 415 TND.")
    out = responder.responder_node(STATE, RUNTIME)
    assert out["reply_checks"]["wrong_weekdays"] == ["saturday"] and out["reply_checks"]["numbers_ok"]
    assert out["reply"] == data_card(prepare_data(RESULT), "en", TODAY)
    assert "Friday, November 27" in out["reply"]                       # the data card writes dates in words too


def test_two_results_give_two_answers_and_both_are_remembered(monkeypatch, stream_events):
    mistral_says(monkeypatch, responder, "Answer.")
    weather = {"topic": "weather", "tool": "get_weather", "arguments": {"city": "Paris", "date": "2026-11-27"},
               "defaults_used": {}, "data": {"found": True, "city": "Paris", "temp_min": 4, "temp_max": 9}}
    out = responder.responder_node({**STATE, "results": [RESULT, weather]}, RUNTIME)
    assert out["reply"] == "Answer.\n\nAnswer." and out["last_results"] == [RESULT, weather]
    assert out["result"] is RESULT and len(out["reply_checks"]["answers"]) == 2


def test_the_question_for_the_second_request_comes_after_the_answer(monkeypatch, stream_events):
    mistral_says(monkeypatch, responder, "Réponse.")
    out = responder.responder_node({**STATE, "conv_lang": "fr", "ask_after": "date"}, RUNTIME)
    assert out["reply"] == "Réponse.\n\nPour quelle date ?"
