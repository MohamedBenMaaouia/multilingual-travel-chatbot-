"""SMOKE TESTS - does the training code still run? (seconds, tiny data; NOT a measure of quality)

A real training takes ~1 minute (classifier) or ~10 minutes on a Colab GPU (NER) and writes a run folder.
Here we only check that every piece works together on a few rows, so a broken training script is caught by the
normal test run.
"""
import copy

import pytest
import yaml

from src.classifier.train import CONFIG, evaluate, inputs, load_rows, make_vectorizer, train_mlp
from src.labels import SUBCATEGORIES
from src.ner import train as ner_train
from src.ner.words import bio_labels, split_words, tags_to_spans


# ---------- Module 3: classifier (MLP on TF-IDF) ----------

def test_classifier_training_runs_on_a_few_rows():
    cfg = yaml.safe_load(open(CONFIG, encoding="utf-8"))
    rows = load_rows(cfg["data"]["train"])
    per_label = {}
    for r in rows:                                       # 8 rows per subcategory, so every class is present
        per_label.setdefault(r["subcategory"], [])
        if len(per_label[r["subcategory"]]) < 8:
            per_label[r["subcategory"]].append(r)
    small = [r for group in per_label.values() for r in group]
    vec = make_vectorizer(cfg["features"])
    X = vec.fit_transform(inputs(small))
    y = [r["subcategory"] for r in small]
    model, best_epoch, history = train_mlp(X, y, X, y, cfg["model"], {"max_epochs": 2, "patience": 1}, cfg["seed"])
    assert len(history) == 2 and 1 <= best_epoch <= 2
    assert set(model.classes_) == set(SUBCATEGORIES)
    metrics = evaluate(model, X, small)
    assert 0.0 <= metrics["accuracy"] <= 1.0 and set(metrics["per_subcategory"]) == set(SUBCATEGORIES)


def test_the_config_has_every_setting_the_script_needs():
    cfg = yaml.safe_load(open(CONFIG, encoding="utf-8"))
    assert {"hidden", "alpha", "learning_rate", "batch_size"} <= set(cfg["model"])
    assert {"max_epochs", "patience"} <= set(cfg["training"])
    assert cfg["output"]["model"].endswith(".joblib")


# ---------- Module 4: NER (XLM-R) ----------

def ner_config():
    return yaml.safe_load(open(ner_train.CONFIG, encoding="utf-8"))


@pytest.mark.parametrize("split", ["train", "val", "challenge"])
def test_every_ner_entity_lines_up_with_word_boundaries(split):
    rows = ner_train.load_rows(ner_config()["data"][split])     # raises if one entity is misaligned
    assert rows


def test_words_to_bio_and_back_gives_the_same_entities():
    rows = ner_train.load_rows(ner_config()["data"]["val"])
    for r in rows:
        words = split_words(r["text"])
        _, labels, _ = bio_labels(r["text"], r["entities"])
        back = tags_to_spans(r["text"], words, labels)
        assert sorted((e["start"], e["end"], e["label"]) for e in back) == \
            sorted((e["start"], e["end"], e["label"]) for e in r["entities"]), r["text"]


def test_bio_labels_on_a_multi_word_place():
    text = "hotel in Port El Kantaoui tomorrow?"
    words, labels, misaligned = bio_labels(text, [{"start": 9, "end": 25, "label": "LOC"},
                                                  {"start": 26, "end": 34, "label": "DATE"}])
    assert list(zip(words, labels)) == [("hotel", "O"), ("in", "O"), ("Port", "B-LOC"), ("El", "I-LOC"),
                                        ("Kantaoui", "I-LOC"), ("tomorrow", "B-DATE"), ("?", "O")]
    assert misaligned == 0


def test_ner_training_runs_on_a_few_rows(tmp_path):
    """A TINY random XLM-R (1 layer, built from a config: nothing is downloaded) trained 2 epochs on CPU."""
    from src.ner.extract import MODEL_DIR
    if not MODEL_DIR.exists():
        pytest.skip("models/ner_xlmr/ not found (its tokenizer is reused here)")
    from transformers import AutoModelForTokenClassification, AutoTokenizer, XLMRobertaConfig
    cfg = copy.deepcopy(ner_config())
    cfg["training"].update({"epochs": 2, "batch_size": 8, "eval_batch_size": 8})
    labels = cfg["model"]["labels"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    tiny = XLMRobertaConfig(vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                            intermediate_size=32, max_position_embeddings=130, num_labels=len(labels),
                            id2label=dict(enumerate(labels)), label2id={lab: i for i, lab in enumerate(labels)})
    model = AutoModelForTokenClassification.from_config(tiny)
    rows = ner_train.load_rows(cfg["data"]["train"])[:16]
    trainer, history, best_epoch = ner_train.fine_tune(cfg, tokenizer, model, rows, rows, tmp_path,
                                                       log=lambda text: None)
    assert len(history) == 2 and best_epoch in (1, 2)
    assert all(h["train_loss"] is not None and 0.0 <= h["val_f1"] <= 1.0 for h in history)
    metrics = ner_train.evaluate_rows(tokenizer, trainer.model, rows[:4])
    assert metrics["messages"] == 4 and 0.0 <= metrics["f1"] <= 1.0 and set(metrics["f1_per_language"]) == {"en", "fr"}


def test_the_ner_config_has_every_setting_the_script_needs():
    cfg = ner_config()
    assert cfg["model"]["labels"] == ["O", "B-LOC", "I-LOC", "B-DATE", "I-DATE"]
    assert {"learning_rate", "warmup", "epochs", "batch_size", "eval_batch_size", "weight_decay", "fp16"} \
        <= set(cfg["training"])
    assert {"train", "val", "challenge"} <= set(cfg["data"]) and "test" not in str(cfg["data"])
