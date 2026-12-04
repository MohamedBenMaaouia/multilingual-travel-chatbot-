"""Module 2 - evaluate the travel filter (Mistral + a prompt) on OUR messages. Nothing is trained.

    python -m src.travel_filter.evaluate              the version in configs/travel_filter.yaml (4 = the bot's)
    python -m src.travel_filter.evaluate --version 3  the previous filter prompt
    python -m src.travel_filter.evaluate --version 1  the zero-shot baseline

The filter is treated like a model: every message of a set is sent to Mistral and its answer is compared with
the true label (is_travel). "Non-travel" is the class we want to DETECT, so:
  precision (non-travel)  of the messages the filter refused, how many really were non-travel?
  recall (non-travel)     of the real non-travel messages, how many did the filter catch?
  false rejection rate    of the real TRAVEL messages, how many were refused? The worst error: a real customer
                          gets "I only answer travel questions". We want it as close to 0 as possible.
  unclear answers         neither TRAVEL nor OTHER (counted as travel, the safe side)
  speed                   seconds per message (the first call, which loads the model, is not counted)

Sets: val (the few-shot examples come from TRAIN, so val is fair) and the filter challenge set.
The TEST set stays untouched for the final evaluation.
Writes runs/travel_filter/<date-time>/: config.yaml, predictions.jsonl (every answer), metrics.json, report.md,
evaluate.log.
"""
import argparse
import json
import statistics
import time

import yaml

from src.labels import LANGS
from src.run_utils import ROOT, Run, git_commit
from src.travel_filter.llm_filter import VERSIONS, classify_travel

CONFIG = ROOT / "configs" / "travel_filter.yaml"


def load_rows(path):
    rows = [json.loads(line) for line in open(ROOT / path, encoding="utf-8") if line.strip()]
    bad = [r.get("id", r.get("text", "")[:30]) for r in rows
           if r.get("lang") not in LANGS or not isinstance(r.get("is_travel"), bool) or not r.get("text", "").strip()]
    if bad:
        raise ValueError(f"{path}: {len(bad)} rows with a bad language, label or text, e.g. {bad[:5]}")
    return rows


def predict_set(rows, model, version, log, name):
    preds, start = [], time.perf_counter()
    for i, r in enumerate(rows, 1):
        out = classify_travel(r["text"], model=model, version=version)
        preds.append({"set": name, "id": r.get("id"), "lang": r["lang"], "text": r["text"], "note": r.get("note"),
                      "truth": r["is_travel"], "pred": out["is_travel"], "label": out["label"], "raw": out["raw"],
                      "unclear": out["label"] == "", "seconds": round(out["seconds"], 3)})
        if i % 50 == 0 or i == len(rows):
            log(f"  {name}: {i}/{len(rows)} ({time.perf_counter() - start:.0f} s)")
    return preds


def filter_metrics(preds):
    """The brief's metrics, with NON-TRAVEL as the class to detect."""
    caught = sum(not p["truth"] and not p["pred"] for p in preds)          # non-travel correctly refused
    refused_travel = sum(p["truth"] and not p["pred"] for p in preds)      # travel wrongly refused (worst)
    let_through = sum(not p["truth"] and p["pred"] for p in preds)         # non-travel wrongly accepted
    n_travel = sum(p["truth"] for p in preds)
    precision = caught / (caught + refused_travel) if caught + refused_travel else None
    recall = caught / (caught + let_through) if caught + let_through else None
    if precision is None or recall is None:
        f1 = None                                   # nothing refused, or no non-travel message in the set
    else:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"messages": len(preds), "travel": n_travel, "non_travel": len(preds) - n_travel,
            "accuracy": sum(p["truth"] == p["pred"] for p in preds) / len(preds) if preds else None,
            "precision_non_travel": precision, "recall_non_travel": recall, "f1_non_travel": f1,
            "false_rejection_rate": refused_travel / n_travel if n_travel else None,
            "false_rejections": refused_travel, "non_travel_let_through": let_through, "non_travel_caught": caught,
            "unclear_answers": sum(p["unclear"] for p in preds)}


def speed(preds):
    times = sorted(p["seconds"] for p in preds)
    return {"mean_s": statistics.mean(times), "median_s": statistics.median(times),
            "p95_s": times[min(len(times) - 1, int(0.95 * len(times)))]} if times else {}


def evaluate(preds):
    return {"all": filter_metrics(preds), **{lang: filter_metrics([p for p in preds if p["lang"] == lang])
                                             for lang in LANGS}, "speed": speed(preds)}


def pct(x):
    return "-" if x is None else f"{x:.1%}"


def write_report(run, cfg, results, preds):
    L = [f"# Travel filter (Mistral, prompt v{cfg['version']}) - run {run.id}", "",
         f"git commit: {git_commit()}  ·  model: `{cfg['model']}`  ·  config: [config.yaml](config.yaml)  ·  "
         f"every answer: [predictions.jsonl](predictions.jsonl)", "",
         "Non-travel is the class to detect. **False rejection rate** = share of real travel messages refused "
         "(the worst error). Unclear answers count as travel.", ""]
    for name, res in results.items():
        a = res["all"]
        L += [f"## {name} ({a['messages']} messages: {a['travel']} travel, {a['non_travel']} non-travel)", "",
              "| | accuracy | precision (non-travel) | recall (non-travel) | F1 (non-travel) | false rejection rate | "
              "unclear |", "|---|---|---|---|---|---|---|"]
        for key in ["all", *LANGS]:
            m = res[key]
            L.append(f"| {key} | {pct(m['accuracy'])} | {pct(m['precision_non_travel'])} | "
                     f"{pct(m['recall_non_travel'])} | {pct(m['f1_non_travel'])} | {pct(m['false_rejection_rate'])} "
                     f"({m['false_rejections']}) | {m['unclear_answers']} |")
        s = res["speed"]
        L += ["", "| | predicted travel | predicted non-travel |", "|---|---|---|",
              f"| really travel | {a['travel'] - a['false_rejections']} | {a['false_rejections']} |",
              f"| really non-travel | {a['non_travel_let_through']} | {a['non_travel_caught']} |", "",
              f"Speed: mean {s['mean_s']:.2f} s, median {s['median_s']:.2f} s, 95% of messages under "
              f"{s['p95_s']:.2f} s.", ""]
        for title, cond in [("Travel refused (false rejections)", lambda p: p["truth"] and not p["pred"]),
                            ("Non-travel let through", lambda p: not p["truth"] and p["pred"]),
                            ("Unclear answers (counted as travel)", lambda p: p["unclear"])]:
            rows = [p for p in preds if p["set"] == name and cond(p)]
            L += [f"### {title}: {len(rows)}", ""]
            if rows:
                L += ["| lang | message | model said |", "|---|---|---|"]
                L += [f"| {p['lang']} | {p['text'].replace('|', '/')} | `{p['raw'].strip()[:40]}` |" for p in rows]
                L.append("")
    run.save_text("report.md", "\n".join(L) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--version", type=int, choices=VERSIONS, help="prompt version (default: the config's)")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.version:
        cfg["version"] = args.version

    run = Run("travel_filter", log_name="evaluate.log")
    run.save_text("config.yaml", yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    run.log(f"run {run.id} | {cfg['model']} prompt v{cfg['version']} | git {git_commit()}")
    sets = {name: load_rows(path) for name, path in cfg["sets"].items()}
    for name, rows in sets.items():
        n_travel = sum(r["is_travel"] for r in rows)
        run.log(f"{name:9s} {len(rows):4d} messages | travel {n_travel} | non-travel {len(rows) - n_travel}")

    first = classify_travel("hello", model=cfg["model"], version=cfg["version"])     # loads the model, not counted
    run.log(f"first call (loads the model): {first['seconds']:.1f} s")
    preds, results = [], {}
    for name, rows in sets.items():
        p = predict_set(rows, cfg["model"], cfg["version"], run.log, name)
        preds += p
        results[name] = evaluate(p)
        a, s = results[name]["all"], results[name]["speed"]
        run.log(f"{name:9s} accuracy {pct(a['accuracy'])} | F1 non-travel {pct(a['f1_non_travel'])} | "
                f"false rejections {pct(a['false_rejection_rate'])} ({a['false_rejections']}) | "
                f"let through {a['non_travel_let_through']} | unclear {a['unclear_answers']} | "
                f"{s['mean_s']:.2f} s/message")

    with open(run.dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    run.save_json("metrics.json", {"run": run.id, "git_commit": git_commit(), "config": cfg, **results})
    write_report(run, cfg, results, preds)
    run.log(f"report: {run.relative('report.md')}")


if __name__ == "__main__":
    main()
