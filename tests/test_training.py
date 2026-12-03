"""SMOKE TESTS - does the training code still run? (seconds, tiny data; NOT a measure of quality)

A real training takes ~1 minute and writes a run folder. Here we only check that every piece works together
on a few rows for 2 epochs, so a broken training script is caught by the normal test run.
"""
import yaml

from src.classifier.train import CONFIG, evaluate, inputs, load_rows, make_vectorizer, train_mlp
from src.labels import SUBCATEGORIES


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
