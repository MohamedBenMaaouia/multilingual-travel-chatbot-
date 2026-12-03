"""Module 3 - train the subcategory classifier (MLP on TF-IDF) with the settings in configs/classifier.yaml.

    python -m src.classifier.train            train the config's setting, evaluate on val, SAVE the model
    python -m src.classifier.train --grid     compare the settings listed under `grid` (saves no model)

Steps (train mode):
  1. load + check the data     travel rows only; input = normalize(text_masked); labels = the 15 subcategories
  2. features                  TF-IDF (words + character pieces), fitted on TRAIN ONLY, then applied to val
  3. train                     MLP one epoch at a time; after each epoch, loss + accuracy on train and val
                               (printed live); early stopping keeps the epoch with the lowest val loss
  4. evaluate on val           accuracy, macro F1, category accuracy, per language, per subcategory,
                               confusion matrix, most frequent mistakes with an example
  5. write the run folder      runs/classifier/<date-time>/: config.yaml, metrics.json, report.md,
                               learning_curves.png, confusion_matrix.png, train.log
  6. save the model            models/classifier/mlp_tfidf.joblib (vectorizer + MLP + settings), read by classify.py

The TEST set is never used here (final evaluation only). Note: val is used for early stopping and to compare
settings, so the val numbers are slightly optimistic.
"""
import argparse
import copy
import json
import math
import time
import warnings
from collections import Counter

import joblib
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")                                   # draw to files, no window
import matplotlib.pyplot as plt                         # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer          # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss  # noqa: E402
from sklearn.neural_network import MLPClassifier                    # noqa: E402
from sklearn.pipeline import FeatureUnion                           # noqa: E402

from src.labels import LANGS, SUBCAT_TO_CAT, SUBCATEGORIES          # noqa: E402
from src.preprocessing.normalize import normalize                   # noqa: E402
from src.run_utils import ROOT, Run, git_commit                     # noqa: E402

CONFIG = ROOT / "configs" / "classifier.yaml"
WORD_PATTERN = r"(?u)\b\w+\b"                           # whole words, 1-letter words included


# --------------------------------------------------------------------------- 1. data

def load_rows(path):
    """Travel rows of one split, checked: a broken file must stop the training, not train a bad model."""
    rows = [json.loads(line) for line in open(ROOT / path, encoding="utf-8") if line.strip()]
    rows = [r for r in rows if r["is_travel"]]           # non-travel messages never reach this model
    bad = [r["id"] for r in rows if r["subcategory"] not in SUBCATEGORIES or not (r.get("text_masked") or "").strip()
           or r["lang"] not in LANGS]
    if bad:
        raise ValueError(f"{path}: {len(bad)} rows with an unknown label / language or an empty text, e.g. {bad[:5]}")
    return rows


def inputs(rows):
    return [normalize(r["text_masked"]) for r in rows]


# --------------------------------------------------------------------------- 2. features

def make_vectorizer(features):
    parts = []
    if features.get("words"):
        parts.append(("words", TfidfVectorizer(token_pattern=WORD_PATTERN)))
    if features.get("chars"):
        c = features["chars"]
        parts.append(("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(c["ngram_min"], c["ngram_max"]),
                                               min_df=c["min_df"], sublinear_tf=c["sublinear_tf"])))
    if not parts:
        raise ValueError("features: enable words and/or chars")
    return FeatureUnion(parts) if len(parts) > 1 else parts[0][1]


# --------------------------------------------------------------------------- 3. training

def train_mlp(X_tr, y_tr, X_va, y_va, model_cfg, training_cfg, seed, log=None):
    """One epoch at a time; keep the epoch with the lowest val loss (early stopping).
    Returns (best model, best epoch, history = one dict per epoch)."""
    mlp = MLPClassifier(hidden_layer_sizes=(model_cfg["hidden"],), activation="relu", solver="adam",
                        learning_rate_init=model_cfg["learning_rate"], batch_size=model_cfg["batch_size"],
                        alpha=model_cfg["alpha"], random_state=seed)
    best, best_loss, best_epoch, history = None, math.inf, 0, []
    if log:
        log(f"{'epoch':>5} | {'train loss':>10} {'val loss':>9} | {'train acc':>9} {'val acc':>8}")
    for epoch in range(1, training_cfg["max_epochs"] + 1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                  # "one epoch only" convergence warnings
            mlp.partial_fit(X_tr, y_tr, classes=SUBCATEGORIES)
        h = {"epoch": epoch,
             "train_loss": log_loss(y_tr, mlp.predict_proba(X_tr), labels=mlp.classes_),
             "val_loss": log_loss(y_va, mlp.predict_proba(X_va), labels=mlp.classes_),
             "train_acc": accuracy_score(y_tr, mlp.predict(X_tr)),
             "val_acc": accuracy_score(y_va, mlp.predict(X_va))}
        history.append(h)
        improved = h["val_loss"] < best_loss
        if improved:
            best, best_loss, best_epoch = copy.deepcopy(mlp), h["val_loss"], epoch
        if log:
            log(f"{epoch:5d} | {h['train_loss']:10.4f} {h['val_loss']:9.4f} | {h['train_acc']:9.2%} "
                f"{h['val_acc']:8.2%}{'  <- best so far' if improved else ''}")
        if not improved and epoch - best_epoch >= training_cfg["patience"]:
            if log:
                log(f"early stopping: no val loss improvement for {training_cfg['patience']} epochs")
            break
    return best, best_epoch, history


# --------------------------------------------------------------------------- 4. evaluation

def evaluate(model, X, rows):
    y = [r["subcategory"] for r in rows]
    pred = list(model.predict(X))
    report = classification_report(y, pred, labels=SUBCATEGORIES, output_dict=True, zero_division=0)
    errors = Counter((t, p) for t, p in zip(y, pred) if t != p)
    examples = {}
    for r, p in zip(rows, pred):
        if r["subcategory"] != p:
            examples.setdefault((r["subcategory"], p), r["text"])
    return {
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "category_accuracy": float(np.mean([SUBCAT_TO_CAT[t] == SUBCAT_TO_CAT[p] for t, p in zip(y, pred)])),
        "accuracy_per_language": {lang: (accuracy_score([t for t, r in zip(y, rows) if r["lang"] == lang],
                                                        [p for p, r in zip(pred, rows) if r["lang"] == lang])
                                         if any(r["lang"] == lang for r in rows) else None)    # None = no rows
                                  for lang in LANGS},
        "per_subcategory": {s: {k: report[s][k] for k in ("precision", "recall", "f1-score", "support")}
                            for s in SUBCATEGORIES},
        "confusion_matrix": confusion_matrix(y, pred, labels=SUBCATEGORIES).tolist(),
        "errors": sum(errors.values()),
        "top_confusions": [{"true": t, "predicted": p, "count": n, "example": examples[(t, p)]}
                           for (t, p), n in errors.most_common(10)],
    }


# --------------------------------------------------------------------------- 5. figures + report

def plot_learning_curves(history, best_epoch, path):
    epochs = [h["epoch"] for h in history]
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))
    for split in ("train", "val"):
        ax_loss.plot(epochs, [h[f"{split}_loss"] for h in history], "o-", ms=3, label=split)
        ax_acc.plot(epochs, [h[f"{split}_acc"] for h in history], "o-", ms=3, label=split)
    for ax in (ax_loss, ax_acc):
        ax.axvline(best_epoch, color="gray", linestyle=":", label=f"kept epoch ({best_epoch})")
        ax.grid(True, which="both", alpha=0.3)
    ax_loss.set_yscale("log")
    ax_loss.set(title="Loss (lower is better, log scale)", xlabel="epoch", ylabel="loss")
    ax_acc.axhline(0.85, color="red", linestyle=":", label="project target (85%)")
    ax_acc.set(title="Accuracy (higher is better)", xlabel="epoch", ylabel="accuracy", ylim=(0.5, 1.01))
    ax_loss.legend()
    ax_acc.legend()
    fig.suptitle("Learning curves - MLP on TF-IDF")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, title, path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(SUBCATEGORIES)):
        for j in range(len(SUBCATEGORIES)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(SUBCATEGORIES)), SUBCATEGORIES, rotation=60, ha="right")
    ax.set_yticks(range(len(SUBCATEGORIES)), SUBCATEGORIES)
    ax.set(xlabel="predicted subcategory", ylabel="true subcategory", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def write_report(run, cfg, data_info, best_epoch, history, train_m, val_m):
    kept = history[best_epoch - 1]
    gap = train_m["accuracy"] - val_m["accuracy"]
    L = [f"# Classifier (MLP on TF-IDF) - run {run.id}", "",
         f"git commit: {git_commit()}  ·  config: [config.yaml](config.yaml)  ·  log: [train.log](train.log)", "",
         "## Data", "",
         f"- train: {data_info['train_rows']} travel messages, val: {data_info['val_rows']} (test not used)",
         f"- features: {data_info['n_features']} TF-IDF columns (fitted on train only)", "",
         "| subcategory | train | val |", "|---|---|---|"]
    L += [f"| {s} | {data_info['train_counts'][s]} | {data_info['val_counts'][s]} |" for s in SUBCATEGORIES]
    L += ["", "## Training", "",
          f"Kept epoch **{best_epoch}** of {len(history)} (lowest val loss {kept['val_loss']:.4f}).", "",
          "![learning curves](learning_curves.png)", "",
          "## Results", "",
          "| | train | val |", "|---|---|---|",
          f"| accuracy | {pct(train_m['accuracy'])} | **{pct(val_m['accuracy'])}** |",
          f"| macro F1 | {pct(train_m['macro_f1'])} | **{pct(val_m['macro_f1'])}** |",
          f"| category accuracy | {pct(train_m['category_accuracy'])} | {pct(val_m['category_accuracy'])} |"]
    L += [f"| accuracy {lang} | {pct(train_m['accuracy_per_language'][lang])} | "
          f"{pct(val_m['accuracy_per_language'][lang])} |" for lang in LANGS]
    L += ["", f"Train - val accuracy gap: {pct(gap)} "
          f"({'small: no strong overfitting' if gap < 0.05 else 'large: the model memorizes the training set'}).",
          "", "### Per subcategory (val)", "", "| subcategory | precision | recall | F1 | rows |", "|---|---|---|---|---|"]
    L += [f"| {s} | {pct(v['precision'])} | {pct(v['recall'])} | {pct(v['f1-score'])} | {int(v['support'])} |"
          for s, v in val_m["per_subcategory"].items()]
    L += ["", "![confusion matrix](confusion_matrix.png)", "",
          f"### Most frequent mistakes (val, {val_m['errors']} in total)", "",
          "| count | true | predicted | example |", "|---|---|---|---|"]
    L += [f"| {c['count']} | {c['true']} | {c['predicted']} | {c['example'].replace('|', '/')} |"
          for c in val_m["top_confusions"]]
    run.save_text("report.md", "\n".join(L) + "\n")


# --------------------------------------------------------------------------- main

def prepare(cfg, log):
    train_rows, val_rows = load_rows(cfg["data"]["train"]), load_rows(cfg["data"]["val"])
    vectorizer = make_vectorizer(cfg["features"])
    X_tr = vectorizer.fit_transform(inputs(train_rows))        # vocabulary + IDF learned from TRAIN ONLY
    X_va = vectorizer.transform(inputs(val_rows))
    log(f"data: train {len(train_rows)} | val {len(val_rows)} travel messages | {X_tr.shape[1]} TF-IDF features")
    return train_rows, val_rows, vectorizer, X_tr, X_va


def train_mode(cfg):
    run = Run("classifier")
    run.save_text("config.yaml", yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    run.log(f"run {run.id} | git {git_commit()} | settings {cfg['model']}")
    train_rows, val_rows, vectorizer, X_tr, X_va = prepare(cfg, run.log)
    y_tr, y_va = [r["subcategory"] for r in train_rows], [r["subcategory"] for r in val_rows]

    t0 = time.perf_counter()
    model, best_epoch, history = train_mlp(X_tr, y_tr, X_va, y_va, cfg["model"], cfg["training"], cfg["seed"], run.log)
    run.log(f"training: {time.perf_counter() - t0:.0f} s, kept epoch {best_epoch}")

    train_m, val_m = evaluate(model, X_tr, train_rows), evaluate(model, X_va, val_rows)
    plot_learning_curves(history, best_epoch, run.dir / "learning_curves.png")
    plot_confusion_matrix(val_m["confusion_matrix"], f"Confusion matrix (val) - accuracy {pct(val_m['accuracy'])}, "
                          f"macro F1 {pct(val_m['macro_f1'])}", run.dir / "confusion_matrix.png")
    data_info = {"train_rows": len(train_rows), "val_rows": len(val_rows), "n_features": X_tr.shape[1],
                 "train_counts": Counter(y_tr), "val_counts": Counter(y_va)}
    write_report(run, cfg, data_info, best_epoch, history, train_m, val_m)
    run.save_json("metrics.json", {"model": "MLP on TF-IDF (scikit-learn)", "run": run.id, "git_commit": git_commit(),
                                   "settings": {**cfg["model"], "features": cfg["features"], "best_epoch": best_epoch},
                                   "train_rows": len(train_rows), "val_rows": len(val_rows),
                                   "train": {k: v for k, v in train_m.items() if k != "confusion_matrix"},
                                   "val": val_m, "history": history})

    out = ROOT / cfg["output"]["model"]
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "mlp": model,
                 "settings": {**cfg["model"], "features": cfg["features"], "best_epoch": best_epoch},
                 "run": run.id, "git_commit": git_commit()}, out)
    run.log(f"\nVAL accuracy {pct(val_m['accuracy'])} | macro F1 {pct(val_m['macro_f1'])} | category accuracy "
            f"{pct(val_m['category_accuracy'])} | " + "  ".join(f"{l} {pct(a)}" for l, a in
                                                                 val_m["accuracy_per_language"].items()))
    run.log(f"report: {run.relative('report.md')}\nmodel:  {out.relative_to(ROOT)}")


def grid_mode(cfg):
    run = Run("classifier", log_name="grid.log")
    run.save_text("config.yaml", yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    run.log(f"grid run {run.id} | git {git_commit()} (no model is saved)")
    train_rows, val_rows, _, X_tr, X_va = prepare(cfg, run.log)
    y_tr, y_va = [r["subcategory"] for r in train_rows], [r["subcategory"] for r in val_rows]
    settings = [dict(cfg["model"])] + [{**cfg["model"], **override} for override in cfg.get("grid", [])]
    results = []
    for s in settings:
        t0 = time.perf_counter()
        model, best_epoch, history = train_mlp(X_tr, y_tr, X_va, y_va, s, cfg["training"], cfg["seed"])
        val_m = evaluate(model, X_va, val_rows)
        results.append({"hidden": s["hidden"], "alpha": s["alpha"], "best_epoch": best_epoch,
                        "train_acc": history[best_epoch - 1]["train_acc"],
                        "val_loss": history[best_epoch - 1]["val_loss"],
                        "val_acc": val_m["accuracy"], "val_macro_f1": val_m["macro_f1"],
                        "current": s == cfg["model"], "seconds": round(time.perf_counter() - t0)})
        r = results[-1]
        run.log(f"hidden {r['hidden']:4d} alpha {r['alpha']:<7} | epoch {r['best_epoch']:2d} | val loss "
                f"{r['val_loss']:.4f} | val acc {pct(r['val_acc'])} | macro F1 {pct(r['val_macro_f1'])} ({r['seconds']} s)")
    results.sort(key=lambda r: -r["val_macro_f1"])
    L = [f"# Classifier grid - run {run.id}", "", "Sorted by val macro F1. (current) = the setting in the config.", "",
         "| hidden | alpha | kept epoch | train acc | val loss | val acc | val macro F1 |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['hidden']}{' (current)' if r['current'] else ''} | {r['alpha']} | {r['best_epoch']} | "
          f"{pct(r['train_acc'])} | {r['val_loss']:.4f} | {pct(r['val_acc'])} | {pct(r['val_macro_f1'])} |"
          for r in results]
    run.save_text("grid.md", "\n".join(L) + "\n")
    run.save_json("grid.json", results)
    run.log(f"\ngrid table: {run.relative('grid.md')}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--grid", action="store_true", help="compare the settings under `grid` (saves no model)")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    grid_mode(cfg) if args.grid else train_mode(cfg)


if __name__ == "__main__":
    main()
