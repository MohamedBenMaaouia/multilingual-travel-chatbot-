"""Module 1 - Evaluate Facebook's pretrained language identifier lid.176 on OUR messages (no training).

Why: lid.176 was measured by its authors on clean full sentences. Our users type short chat messages
("paris ?", "vol tunis djerba svp"), so we measure it on our own data before the bot relies on it.

What is scored, for every message:
  A. raw       : lid.176's top answer among its 176 languages (anything that isn't en / fr is wrong)
  B. en_vs_fr  : only P(en) and P(fr) are compared, the larger wins (a candidate decision rule)

Sets: train + val of our dataset (lid.176 never trained on them, so both are fair to use; the TEST set
stays untouched for the final evaluation), the language challenge set, and the short-messages set
(greetings / one-word replies) if its file exists.

Run from the repo root:
    python -m src.lang_detect.evaluate
Writes runs/lang_detect/<date-time>/ : config.json, metrics.json, report.md, mistakes.jsonl
"""

import hashlib
import json
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import fasttext

from src.labels import LANGS

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "lang_detect" / "lid.176.ftz"
MODEL_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
SETS = {
    "train": ROOT / "data" / "processed" / "train.jsonl",
    "val": ROOT / "data" / "processed" / "val.jsonl",
    "challenge": ROOT / "data" / "challenge" / "lang_challenge.jsonl",
    "short_messages": ROOT / "data" / "challenge" / "lang_short_messages.jsonl",
}
RUNS = ROOT / "runs" / "lang_detect"
LENGTH_BUCKETS = [(1, 3, "1-2 words"), (3, 6, "3-5 words"), (6, 10_000, "6+ words")]       # from <= x < to
CONFIDENCE_BUCKETS = [(0.0, 0.5, "< 0.50"), (0.5, 0.8, "0.50-0.80"), (0.8, 1.01, ">= 0.80")]


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Download it from {MODEL_URL}")
    fasttext.FastText.eprint = lambda *args, **kwargs: None      # silence fastText's load warning
    return fasttext.load_model(str(MODEL_PATH))


def predict(model, text):
    """-> top language, its probability, P(en), P(fr), the 3 best (language, probability)."""
    labels, probs = model.predict(text.replace("\n", " "), k=-1)   # all 176 languages, best first
    p = {lab.replace("__label__", ""): min(float(pr), 1.0) for lab, pr in zip(labels, probs)}
    ranked = sorted(p.items(), key=lambda kv: -kv[1])
    return {"top": ranked[0][0], "top_p": ranked[0][1], "p_en": p.get("en", 0.0), "p_fr": p.get("fr", 0.0),
            "top3": [(lang, round(pr, 3)) for lang, pr in ranked[:3]]}


def score(rows):
    """Accuracy of both readings, per language, + other-language rate, + en/fr confusion (reading B)."""
    out = {"n": len(rows)}
    for reading in ("raw", "en_vs_fr"):
        ok = [r[reading] == r["lang"] for r in rows]
        out[reading] = {"accuracy": sum(ok) / len(rows) if rows else None,
                        "errors": len(rows) - sum(ok),
                        "per_language": {}}
        for lang in LANGS:
            sub = [r for r in rows if r["lang"] == lang]
            out[reading]["per_language"][lang] = (sum(r[reading] == lang for r in sub) / len(sub)) if sub else None
    out["raw"]["not_en_or_fr"] = sum(r["raw"] not in LANGS for r in rows)
    out["raw"]["other_languages"] = dict(Counter(r["raw"] for r in rows if r["raw"] not in LANGS).most_common(10))
    # precision / recall / F1 per language for reading B (only en / fr can be predicted)
    prf = {}
    for lang in LANGS:
        tp = sum(r["en_vs_fr"] == lang and r["lang"] == lang for r in rows)
        fp = sum(r["en_vs_fr"] == lang and r["lang"] != lang for r in rows)
        fn = sum(r["en_vs_fr"] != lang and r["lang"] == lang for r in rows)
        p = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        prf[lang] = {"precision": p, "recall": rec, "f1": 2 * p * rec / (p + rec) if p + rec else 0.0}
    out["en_vs_fr"]["prf"] = prf
    out["en_vs_fr"]["confusion"] = {t: {p: sum(r["lang"] == t and r["en_vs_fr"] == p for r in rows) for p in LANGS}
                                    for t in LANGS}
    return out


def bucket_table(rows, key, buckets):
    """Rows per bucket and accuracy of both readings in each bucket."""
    table = []
    for lo, hi, name in buckets:
        sub = [r for r in rows if lo <= key(r) < hi]
        acc = lambda reading: (sum(r[reading] == r["lang"] for r in sub) / len(sub)) if sub else None
        table.append({"bucket": name, "n": len(sub), "raw": acc("raw"), "en_vs_fr": acc("en_vs_fr")})
    return table


def n_words(r):
    return len(r["text"].split())


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip() + " (+ uncommitted changes)" * bool(
            subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout)
    except OSError:
        return None


def write_report(path, config, metrics, mistakes):
    L = [f"# lid.176 on our data ({config['run']})", "",
         "No training: this measures Facebook's pretrained language identifier on our messages.",
         "- **A. raw**: lid.176's top answer among its 176 languages (anything other than en/fr is wrong).",
         "- **B. en vs fr**: only P(en) and P(fr) are compared; the larger wins.", "",
         "## Accuracy per set", "",
         "| set | rows | A raw | A: answered neither en nor fr | B en vs fr | B en | B fr |", "|---|---|---|---|---|---|---|"]
    for name, m in metrics["sets"].items():
        L.append(f"| {name} | {m['n']} | {pct(m['raw']['accuracy'])} | {m['raw']['not_en_or_fr']} "
                 f"| {pct(m['en_vs_fr']['accuracy'])} | {pct(m['en_vs_fr']['per_language']['en'])} "
                 f"| {pct(m['en_vs_fr']['per_language']['fr'])} |")
    main = metrics["sets"]["train+val"]
    L += ["", "## train + val in detail", "",
          "Per language, reading A (raw): " + ", ".join(f"{l} {pct(a)}" for l, a in main["raw"]["per_language"].items()),
          "", "Languages lid.176 answered instead of en/fr (reading A): "
          + (", ".join(f"{l} ×{n}" for l, n in main["raw"]["other_languages"].items()) or "none"), "",
          "Reading B, precision / recall / F1:", "", "| language | precision | recall | F1 |", "|---|---|---|---|"]
    for lang, v in main["en_vs_fr"]["prf"].items():
        L.append(f"| {lang} | {pct(v['precision'])} | {pct(v['recall'])} | {pct(v['f1'])} |")
    L += ["", "Reading B, confusion matrix (rows = true language, columns = predicted):", "",
          "| true \\ predicted | " + " | ".join(LANGS) + " |", "|---|" + "---|" * len(LANGS)]
    for t, row in main["en_vs_fr"]["confusion"].items():
        L.append(f"| {t} | " + " | ".join(str(row[p]) for p in LANGS) + " |")
    for title, key in (("By message length (train + val)", "by_length"),
                       ("By lid.176's confidence in its top answer (train + val)", "by_confidence")):
        L += ["", f"## {title}", "", "| bucket | rows | A raw | B en vs fr |", "|---|---|---|---|"]
        L += [f"| {b['bucket']} | {b['n']} | {pct(b['raw'])} | {pct(b['en_vs_fr'])} |" for b in metrics[key]]
    L += ["", f"Speed: {metrics['ms_per_message']:.3f} ms per message (all 176 probabilities, CPU).", "",
          "## Mistakes of reading B (en vs fr), all sets", "",
          "| set | true | text | lid.176 top 3 |", "|---|---|---|---|"]
    for m in mistakes:
        if m["en_vs_fr"] != m["lang"]:
            L.append(f"| {m['set']} | {m['lang']} | {m['text'].replace('|', '/')} | "
                     + ", ".join(f"{l} {p}" for l, p in m["top3"]) + " |")
    n_raw_only = sum(m["en_vs_fr"] == m["lang"] for m in mistakes)
    L += ["", f"Reading A has {n_raw_only} more mistakes that reading B gets right (top answer neither en nor fr); "
          "all are listed in mistakes.jsonl."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    model = load_model()
    run = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = RUNS / run
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_by_set, n_pred, seconds = {}, 0, 0.0
    for name, path in SETS.items():
        if not path.exists():
            print(f"[skip] {name}: {path.relative_to(ROOT)} not found")
            continue
        rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        rows = [r for r in rows if r.get("lang") in LANGS]
        for r in rows:
            t0 = time.perf_counter()
            pred = predict(model, r["text"])
            seconds += time.perf_counter() - t0
            n_pred += 1
            r.update(pred, raw=pred["top"], en_vs_fr="en" if pred["p_en"] >= pred["p_fr"] else "fr", set=name)
        rows_by_set[name] = rows
        print(f"{name:15} {len(rows):5d} rows scored")

    combined = rows_by_set["train"] + rows_by_set["val"]
    metrics = {"sets": {name: score(rows) for name, rows in rows_by_set.items()},
               "by_length": bucket_table(combined, n_words, LENGTH_BUCKETS),
               "by_confidence": bucket_table(combined, lambda r: r["top_p"], CONFIDENCE_BUCKETS),
               "ms_per_message": 1000 * seconds / n_pred}
    metrics["sets"]["train+val"] = score(combined)

    mistakes = [{k: r[k] for k in ("set", "id", "lang", "text", "raw", "en_vs_fr", "top_p", "p_en", "p_fr", "top3")
                 if k in r}
                for rows in rows_by_set.values() for r in rows if r["raw"] != r["lang"] or r["en_vs_fr"] != r["lang"]]

    config = {"run": run, "model": str(MODEL_PATH.relative_to(ROOT)), "model_url": MODEL_URL,
              "model_sha256": hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
              "fasttext_version": getattr(fasttext, "__version__", None), "git_commit": git_commit(),
              "input": "message text as typed (no lowercasing, newlines replaced by spaces)",
              "sets": {name: {"file": str(SETS[name].relative_to(ROOT)), "rows": len(rows)}
                       for name, rows in rows_by_set.items()}}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with open(out_dir / "mistakes.jsonl", "w", encoding="utf-8") as f:
        for m in mistakes:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    write_report(out_dir / "report.md", config, metrics, mistakes)

    print()
    for name, m in metrics["sets"].items():
        print(f"{name:15} A raw {pct(m['raw']['accuracy']):>7} (neither en nor fr: {m['raw']['not_en_or_fr']:3d})"
              f" | B en vs fr {pct(m['en_vs_fr']['accuracy']):>7}")
    print(f"\nReport: {(out_dir / 'report.md').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
