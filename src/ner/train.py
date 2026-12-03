"""Module 4 - fine-tune XLM-RoBERTa for NER (LOC, DATE) with the settings in configs/ner.yaml.

    python -m src.ner.train              train on a GPU (Colab: notebooks/04_ner_colab_launcher.ipynb), SAVE the model
    python -m src.ner.train --evaluate   re-check the model in models/ner_xlmr/ on this PC (trains nothing)

Steps (train mode):
  1. load + check the data   every message (travel and non-travel), ORIGINAL text; every entity must start and
                             end on word boundaries (src/ner/words.py), otherwise the script stops
  2. words -> BIO labels     one label per word (O, B-LOC, I-LOC, B-DATE, I-DATE)
     -> sub-word tokens      XLM-R cuts words into pieces: the FIRST piece of a word gets the word's label,
                             the other pieces and the special tokens get -100 = "ignore in the loss"
  3. fine-tune               Hugging Face Trainer (AdamW, warmup then linear decay); after each epoch: train loss,
                             val loss, val entity F1 (printed live); the epoch with the best val F1 is kept
  4. evaluate                train (fit check), val, challenge set: entity-level precision / recall / F1
                             (seqeval: an entity counts only if its label AND both boundaries are right),
                             per label, per language, and every message with a mistake.
                             Evaluated word by word with the SAME function the bot uses (src/ner/extract.py)
  5. write the run folder    runs/ner/<date-time>/: config.yaml, metrics.json, report.md, learning_curves.png,
                             train.log
  6. save the model          models/ner_xlmr/ in 16-bit (~560 MB), read by src/ner/extract.py

The TEST set is never used here (final evaluation only). Val chooses the epoch, so its numbers are slightly optimistic.
"""
import argparse
import json
import shutil
import time
from collections import Counter

import matplotlib
import torch
import yaml

matplotlib.use("Agg")                                   # draw to files, no window
import matplotlib.pyplot as plt                         # noqa: E402
import numpy as np                                      # noqa: E402
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score  # noqa: E402
from transformers import (AutoModelForTokenClassification, AutoTokenizer,  # noqa: E402
                          DataCollatorForTokenClassification, Trainer, TrainerCallback, TrainingArguments, set_seed)

from src.labels import LANGS                                        # noqa: E402
from src.ner.extract import predict_word_tags                       # noqa: E402
from src.ner.words import bio_labels, split_words, tags_to_spans    # noqa: E402
from src.run_utils import ROOT, Run, git_commit                     # noqa: E402

CONFIG = ROOT / "configs" / "ner.yaml"


# --------------------------------------------------------------------------- 1. data

def load_rows(path):
    """All messages of one file, checked: a broken file must stop the training, not train a bad model."""
    rows = [json.loads(line) for line in open(ROOT / path, encoding="utf-8") if line.strip()]
    problems = []
    for r in rows:
        if r["lang"] not in LANGS or not r["text"].strip():
            problems.append(f"{r.get('id', r['text'][:30])}: unknown language or empty text")
        elif any(e["label"] not in ("LOC", "DATE") for e in r["entities"]):
            problems.append(f"{r.get('id', r['text'][:30])}: entity label other than LOC / DATE")
        elif bio_labels(r["text"], r["entities"])[2]:
            problems.append(f"{r.get('id', r['text'][:30])}: entity not aligned with word boundaries")
    if problems:
        raise ValueError(f"{path}: {len(problems)} bad rows, e.g. {problems[:5]}")
    return rows


def describe(name, rows):
    n_loc = sum(e["label"] == "LOC" for r in rows for e in r["entities"])
    n_date = sum(e["label"] == "DATE" for r in rows for e in r["entities"])
    langs = Counter(r["lang"] for r in rows)
    return {"set": name, "messages": len(rows), "LOC": n_loc, "DATE": n_date, **{lang: langs[lang] for lang in LANGS}}


# --------------------------------------------------------------------------- 2. words -> tokens

def encode(tokenizer, row, label2id, max_length):
    """Tokenize the words of one message and give each token its training label (-100 = ignored)."""
    words, labels, _ = bio_labels(row["text"], row["entities"])
    enc = tokenizer(words, is_split_into_words=True, truncation=True, max_length=max_length)
    aligned, previous = [], None
    for wid in enc.word_ids():
        if wid is None or wid == previous:
            aligned.append(-100)                 # special token <s> </s>, or 2nd/3rd piece of a word
        else:
            aligned.append(label2id[labels[wid]])
        previous = wid
    enc["labels"] = aligned
    return enc


class EncodedRows(torch.utils.data.Dataset):
    def __init__(self, tokenizer, rows, label2id, max_length):
        self.items = [encode(tokenizer, r, label2id, max_length) for r in rows]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


# --------------------------------------------------------------------------- 3. fine-tuning

class LiveLog(TrainerCallback):
    """One line per epoch in the run log (the Trainer's own progress bar shows the steps)."""

    def __init__(self, log):
        self.log = log

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        train_loss = [h["loss"] for h in state.log_history if "loss" in h]
        self.log(f"epoch {round(state.epoch):2d} | train loss {train_loss[-1] if train_loss else float('nan'):.4f} | "
                 f"val loss {metrics['eval_loss']:.4f} | val entity F1 {metrics['eval_f1']:.2%}")


def first_piece_tags(predictions, label_ids, id2label):
    """Logits + token labels -> one tag list per message, keeping only the first piece of each word."""
    pred_ids = np.argmax(predictions, axis=-1)
    true_tags, pred_tags = [], []
    for p_row, l_row in zip(pred_ids, label_ids):
        keep = [(id2label[int(l)], id2label[int(p)]) for p, l in zip(p_row, l_row) if l != -100]
        true_tags.append([t for t, _ in keep])
        pred_tags.append([p for _, p in keep])
    return true_tags, pred_tags


def build_model(model_cfg):
    labels = model_cfg["labels"]
    tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"])
    model = AutoModelForTokenClassification.from_pretrained(
        model_cfg["name"], num_labels=len(labels), id2label=dict(enumerate(labels)),
        label2id={label: i for i, label in enumerate(labels)})
    return tokenizer, model


def fine_tune(cfg, tokenizer, model, train_rows, val_rows, checkpoint_dir, log=print):
    """-> (trainer, history, best_epoch). The trainer's model is the best epoch's (val entity F1)."""
    set_seed(cfg["seed"])
    t = cfg["training"]
    labels = cfg["model"]["labels"]
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = dict(enumerate(labels))
    train_ds = EncodedRows(tokenizer, train_rows, label2id, cfg["model"]["max_length"])
    val_ds = EncodedRows(tokenizer, val_rows, label2id, cfg["model"]["max_length"])
    fp16 = t["fp16"] and torch.cuda.is_available()
    if t["fp16"] and not fp16:
        log("no GPU: fp16 is switched off (training on CPU is very slow; use Colab)")

    def compute_metrics(eval_pred):
        true_tags, pred_tags = first_piece_tags(eval_pred.predictions, eval_pred.label_ids, id2label)
        return {"precision": precision_score(true_tags, pred_tags), "recall": recall_score(true_tags, pred_tags),
                "f1": f1_score(true_tags, pred_tags)}

    args = TrainingArguments(
        output_dir=str(checkpoint_dir), learning_rate=t["learning_rate"], warmup_steps=t["warmup"],
        num_train_epochs=t["epochs"], per_device_train_batch_size=t["batch_size"],
        per_device_eval_batch_size=t["eval_batch_size"], weight_decay=t["weight_decay"], fp16=fp16,
        eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="f1", greater_is_better=True,
        save_total_limit=1, seed=cfg["seed"], report_to="none")
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorForTokenClassification(tokenizer), compute_metrics=compute_metrics,
                      callbacks=[LiveLog(log)])
    trainer.train()

    logs = trainer.state.log_history
    train_loss = [h["loss"] for h in logs if "loss" in h]
    evals = [h for h in logs if "eval_loss" in h]
    history = [{"epoch": i + 1, "train_loss": train_loss[i] if i < len(train_loss) else None,
                "val_loss": e["eval_loss"], "val_f1": e["eval_f1"]} for i, e in enumerate(evals)]
    best_epoch = max(history, key=lambda h: h["val_f1"])["epoch"]   # first epoch with the best F1, as the Trainer
    return trainer, history, best_epoch


# --------------------------------------------------------------------------- 4. evaluation

def evaluate_rows(tokenizer, model, rows):
    """Entity-level scores, measured word by word exactly as the bot predicts (predict_word_tags)."""
    model.eval()
    true_tags, pred_tags, mistakes = [], [], []
    for r in rows:
        words = split_words(r["text"])
        gold = bio_labels(r["text"], r["entities"])[1]
        pred = predict_word_tags(tokenizer, model, [w for w, _, _ in words]) if words else []
        true_tags.append(gold)
        pred_tags.append(pred)
        if gold != pred:
            true_ents = sorted((r["text"][e["start"]:e["end"]], e["label"]) for e in r["entities"])
            pred_ents = sorted((e["text"], e["label"]) for e in tags_to_spans(r["text"], words, pred))
            if true_ents != pred_ents:
                mistakes.append({"lang": r["lang"], "text": r["text"], "true": true_ents, "predicted": pred_ents})
    report = classification_report(true_tags, pred_tags, output_dict=True, zero_division=0)
    per_language = {}
    for lang in LANGS:
        idx = [i for i, r in enumerate(rows) if r["lang"] == lang]
        per_language[lang] = (f1_score([true_tags[i] for i in idx], [pred_tags[i] for i in idx], zero_division=0)
                              if idx else None)
    return {"messages": len(rows), "f1": f1_score(true_tags, pred_tags, zero_division=0),
            "precision": precision_score(true_tags, pred_tags, zero_division=0),
            "recall": recall_score(true_tags, pred_tags, zero_division=0),
            "per_label": {k: {m: float(v) for m, v in report[k].items()} for k in ("LOC", "DATE") if k in report},
            "f1_per_language": per_language, "mistakes": mistakes}


def plot_learning_curves(history, best_epoch, path):
    epochs = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(epochs, [h["train_loss"] for h in history], "o-", label="train loss")
    a1.plot(epochs, [h["val_loss"] for h in history], "o-", label="val loss")
    a1.set(title="Loss per epoch", xlabel="epoch")
    a2.plot(epochs, [h["val_f1"] for h in history], "o-", color="green", label="val entity F1")
    a2.set(title="Val entity F1 per epoch", xlabel="epoch",
           ylim=(min(h["val_f1"] for h in history) - 0.02, 1.0))
    for ax in (a1, a2):
        ax.axvline(best_epoch, color="grey", linestyle="--", label=f"kept (epoch {best_epoch})")
        ax.legend()
        ax.grid(alpha=0.3)
        ax.set_xticks(epochs)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- 5. report

def pct(x):
    return "-" if x is None else f"{x:.1%}"


def results_section(name, m, max_mistakes=None):
    L = [f"### {name} ({m['messages']} messages)", "",
         f"Entity F1 **{pct(m['f1'])}** (precision {pct(m['precision'])}, recall {pct(m['recall'])})", "",
         "| label | precision | recall | F1 | entities |", "|---|---|---|---|---|"]
    L += [f"| {k} | {pct(v['precision'])} | {pct(v['recall'])} | {pct(v['f1-score'])} | {int(v['support'])} |"
          for k, v in m["per_label"].items()]
    L += ["", "| language | entity F1 |", "|---|---|"]
    L += [f"| {lang} | {pct(f)} |" for lang, f in m["f1_per_language"].items()]
    shown = m["mistakes"] if max_mistakes is None else m["mistakes"][:max_mistakes]
    L += ["", f"Messages with at least one mistake: **{len(m['mistakes'])}**"
          + (f" (first {len(shown)} shown)" if len(shown) < len(m["mistakes"]) else ""), ""]
    if shown:
        L += ["| lang | message | true | predicted |", "|---|---|---|---|"]
        fmt = lambda ents: ", ".join(f"{t} ({lab})" for t, lab in ents) or "(none)"   # noqa: E731
        L += [f"| {x['lang']} | {x['text'].replace('|', '/')} | {fmt(x['true'])} | {fmt(x['predicted'])} |"
              for x in shown]
    return L + [""]


def write_report(run, cfg, data_info, results, history=None, best_epoch=None, mode="train"):
    title = "fine-tuning" if mode == "train" else f"re-evaluation of {cfg['output']['model_dir']}/ on this PC"
    L = [f"# NER (XLM-RoBERTa) - {title} - run {run.id}", "",
         f"git commit: {git_commit()}  ·  config: [config.yaml](config.yaml)  ·  log: [{run.log_file.name}]"
         f"({run.log_file.name})", "",
         "## Data", "", "| set | messages | LOC | DATE | " + " | ".join(LANGS) + " |",
         "|---|---|---|---|" + "---|" * len(LANGS)]
    L += [f"| {d['set']} | {d['messages']} | {d['LOC']} | {d['DATE']} | " + " | ".join(str(d[lang]) for lang in LANGS)
          + " |" for d in data_info]
    L += ["", "The test set is not used. The challenge set holds places and dates outside our lexicons "
          "(train / val / test only contain lexicon entities, so they overestimate real-world quality).", ""]
    if history:
        L += ["## Training", "", f"Kept epoch **{best_epoch}** of {len(history)} (best val entity F1).", "",
              "| epoch | train loss | val loss | val entity F1 |", "|---|---|---|---|"]
        L += [f"| {h['epoch']}{' (kept)' if h['epoch'] == best_epoch else ''} | {h['train_loss']:.4f} | "
              f"{h['val_loss']:.4f} | {pct(h['val_f1'])} |" for h in history]
        L += ["", "![learning curves](learning_curves.png)", ""]
    L += ["## Results", ""]
    if "train" in results:
        gap = results["train"]["f1"] - results["val"]["f1"]
        L += [f"Train entity F1 {pct(results['train']['f1'])} vs val {pct(results['val']['f1'])}: gap {pct(gap)} "
              f"({'small: good fit, no strong overfitting' if gap < 0.03 else 'large: the model memorizes train'}).",
              ""]
    for key, name, limit in [("val", "Val", None), ("challenge", "Challenge set (unseen places / dates)", None),
                             ("train", "Train", 20)]:
        if key in results:
            L += results_section(name, results[key], limit)
    run.save_text("report.md", "\n".join(L) + "\n")


# --------------------------------------------------------------------------- main

def load_sets(cfg, names, log):
    sets = {name: load_rows(cfg["data"][name]) for name in names}
    data_info = [describe(name, rows) for name, rows in sets.items()]
    for d in data_info:
        log(f"{d['set']:9s} {d['messages']:5d} messages | LOC {d['LOC']:5d} | DATE {d['DATE']:4d} | "
            + " ".join(f"{lang} {d[lang]}" for lang in LANGS))
    return sets, data_info


def evaluate_all(tokenizer, model, sets, log):
    results = {}
    for name, rows in sets.items():
        start = time.perf_counter()
        results[name] = evaluate_rows(tokenizer, model, rows)
        m = results[name]
        log(f"{name:9s} entity F1 {m['f1']:.2%} (P {m['precision']:.2%}, R {m['recall']:.2%}) | "
            + " ".join(f"{k} {v['f1-score']:.2%}" for k, v in m["per_label"].items())
            + f" | {len(m['mistakes'])} messages with a mistake | {time.perf_counter() - start:.0f} s")
    return results


def train_mode(cfg):
    run = Run("ner")
    run.save_text("config.yaml", yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    run.log(f"run {run.id} | git {git_commit()} | GPU: "
            f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    sets, data_info = load_sets(cfg, ["train", "val", "challenge"], run.log)

    tokenizer, model = build_model(cfg["model"])
    run.log(f"{cfg['model']['name']}: {sum(p.numel() for p in model.parameters()) / 1e6:.0f} million weights")
    checkpoints = run.dir / "checkpoints"                 # temporary (several GB), deleted after training
    trainer, history, best_epoch = fine_tune(cfg, tokenizer, model, sets["train"], sets["val"], checkpoints,
                                             run.log)
    shutil.rmtree(checkpoints, ignore_errors=True)
    model = trainer.model
    run.log(f"kept epoch {best_epoch} (best val entity F1)")
    plot_learning_curves(history, best_epoch, run.dir / "learning_curves.png")

    results = evaluate_all(tokenizer, model, sets, run.log)
    run.save_json("metrics.json", {"mode": "train", "run": run.id, "git_commit": git_commit(), "config": cfg,
                                   "data": data_info, "best_epoch": best_epoch, "history": history, **results})
    write_report(run, cfg, data_info, results, history, best_epoch)

    out = ROOT / cfg["output"]["model_dir"]
    shutil.rmtree(out, ignore_errors=True)                # never mix files of an old model with the new one
    model.half().save_pretrained(out)                     # 16-bit: half the size; extract.py loads it as 32-bit
    tokenizer.save_pretrained(out)
    (out / "training_run.json").write_text(json.dumps({"run": run.id, "git_commit": git_commit(),
                                                       "best_epoch": best_epoch, "val_f1": results["val"]["f1"],
                                                       "challenge_f1": results["challenge"]["f1"]}, indent=2),
                                           encoding="utf-8")
    run.log(f"model saved to {cfg['output']['model_dir']}/ | report: {run.relative('report.md')}")


def evaluate_mode(cfg):
    from src.ner.extract import _load                     # the bot's own loading (fp16 file -> 32-bit)
    run = Run("ner", log_name="evaluate.log")
    run.save_text("config.yaml", yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    run.log(f"run {run.id} | re-evaluating {cfg['output']['model_dir']}/ on this PC | git {git_commit()}")
    sets, data_info = load_sets(cfg, ["val", "challenge"], run.log)
    tokenizer, model = _load()
    results = evaluate_all(tokenizer, model, sets, run.log)
    run.save_json("metrics.json", {"mode": "evaluate", "run": run.id, "git_commit": git_commit(), "config": cfg,
                                   "data": data_info, **results})
    write_report(run, cfg, data_info, results, mode="evaluate")
    run.log(f"report: {run.relative('report.md')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--evaluate", action="store_true", help="re-check the saved model, train nothing")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    evaluate_mode(cfg) if args.evaluate else train_mode(cfg)


if __name__ == "__main__":
    main()
