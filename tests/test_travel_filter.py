"""UNIT TESTS - the travel filter's prompt and its evaluation code, WITHOUT calling the LLM (seconds).

The filter's real answers are tested in test_models.py (needs Ollama) and measured by src/travel_filter/evaluate.py.
"""
import json

import pytest

from src.labels import LANGS
from src.run_utils import ROOT
from src.travel_filter.evaluate import filter_metrics, load_rows
from src.travel_filter.llm_filter import FEW_SHOT, PROMPT_V1, PROMPT_V3, build_messages, read_label


def texts(split):
    return {json.loads(line)["text"]: json.loads(line) for line in open(ROOT / "data" / "processed" / f"{split}.jsonl",
                                                                       encoding="utf-8")}


def test_every_few_shot_example_comes_from_train_with_its_label():
    train = texts("train")
    for text, label in FEW_SHOT:
        assert text in train, text
        assert train[text]["is_travel"] == (label == "TRAVEL"), text
        assert train[text]["lang"] in LANGS


def test_no_few_shot_example_is_in_val_or_test():
    others = set(texts("val")) | set(texts("test"))
    assert not [t for t, _ in FEW_SHOT if t in others]


def test_prompts_name_only_english_and_french():
    for prompt in (PROMPT_V1, PROMPT_V3):
        assert "English or French" in prompt


def test_v3_sends_the_examples_as_previous_turns():
    messages = build_messages("hello", version=3)
    assert len(messages) == 1 + 2 * len(FEW_SHOT) + 1                 # system + (example, answer) pairs + message
    assert messages[0]["role"] == "system" and messages[-1] == {"role": "user", "content": "hello"}
    assert messages[2]["content"] == json.dumps({"label": FEW_SHOT[0][1]})


def test_v1_is_zero_shot_and_unknown_versions_are_refused():
    assert len(build_messages("hello", version=1)) == 2
    with pytest.raises(ValueError):
        build_messages("hello", version=2)


@pytest.mark.parametrize("raw, version, label", [
    ('{"label": "TRAVEL"}', 3, "TRAVEL"), ('{"label": "OTHER"}', 3, "OTHER"), ("not json", 3, ""),
    ("TRAVEL", 1, "TRAVEL"), (" other.", 1, "OTHER"), ("WEATHER", 1, ""),      # unclear -> "" (counted as travel)
])
def test_reading_the_models_answer(raw, version, label):
    assert read_label(raw, version) == label


def test_filter_metrics_on_hand_made_predictions():
    p = lambda truth, pred, unclear=False: {"truth": truth, "pred": pred, "unclear": unclear}   # noqa: E731
    preds = [p(True, True), p(True, True), p(True, True, unclear=True), p(True, False),   # 1 travel refused
             p(False, False), p(False, False), p(False, True)]                            # 1 non-travel let through
    m = filter_metrics(preds)
    assert (m["travel"], m["non_travel"], m["false_rejections"], m["non_travel_let_through"]) == (4, 3, 1, 1)
    assert m["precision_non_travel"] == 2 / 3 and m["recall_non_travel"] == 2 / 3
    assert m["f1_non_travel"] == pytest.approx(2 / 3) and m["false_rejection_rate"] == 1 / 4
    assert m["accuracy"] == 5 / 7 and m["unclear_answers"] == 1


def test_filter_metrics_when_nothing_is_refused():
    m = filter_metrics([{"truth": True, "pred": True, "unclear": False}])
    assert m["precision_non_travel"] is None and m["f1_non_travel"] is None and m["false_rejection_rate"] == 0.0


def test_the_challenge_set_is_valid_and_not_in_the_dataset():
    rows = load_rows("data/challenge/travel_filter_challenge.jsonl")
    assert {r["lang"] for r in rows} == set(LANGS) and {r["is_travel"] for r in rows} == {True, False}
    dataset = {t.lower() for split in ("train", "val", "test") for t in texts(split)}
    assert not [r["text"] for r in rows if r["text"].lower() in dataset]
