"""Module 5 - evaluate the whole bot on multi-turn conversations. Nothing is trained.

    python -m src.pipeline.evaluate_conversations                         the bot (configs/conversations.yaml)
    python -m src.pipeline.evaluate_conversations --understanding rules   the previous design, for comparison

Each conversation of data/challenge/conversations.jsonl is played through the REAL graph (lid.176, NER + rules,
classifier, Mistral's understanding call, Supervisor, experts, memory), one message after the other, in its own
memory (thread_id). After each message we read what the bot DID and compare it with what it should have done:

    answer   which subject(s) it answered, with which values (city, date, amount...) given to the data tools
    ask      which missing information it asked for
    refuse   the fixed "I can only help with travel" reply
    chat     a small-talk reply (greeting, thanks...)
    unclear  "I didn't understand" (or the help message after two misunderstood messages)
    help     the help message with examples of what the bot can do

Only the answer WRITING by Mistral (Responder + Chat agent) is switched off: the bot then uses its own fallbacks
(the data card with the real data, the fixed chat reply), which are instant and always the same. It does not change
what the bot does, the next message still sees a realistic "bot's last message", and the set stays fast (~2-4 s
per message instead of ~15 s).

Scores: turn accuracy (messages handled right) and conversation accuracy (every message of the conversation right),
in total and per language. Writes runs/conversations/<date-time>/: config.yaml, turns.jsonl, metrics.json,
report.md, evaluate.log.
"""
import argparse
import json
import statistics
import time
from datetime import date

import yaml

from src.labels import LANGS
from src.run_utils import ROOT, Run, git_commit

CONFIG = ROOT / "configs" / "conversations.yaml"


def no_writer(model, messages, **kwargs):
    raise ConnectionError("answer writing switched off for the evaluation")      # -> the fallbacks answer
    yield                                                                          # (makes this a generator)


def load_conversations(path):
    convs = [json.loads(line) for line in open(ROOT / path, encoding="utf-8") if line.strip()]
    for c in convs:
        assert c["lang"] in LANGS and c["turns"], c["id"]
    return convs


def what_the_bot_did(s):
    """The final state of a turn -> {"do": ..., ...} in the same format as the expectations."""
    from src.pipeline import chat_agent
    route = s.get("route")
    if route == "clarifier":
        pending = s.get("pending") or {}
        return {"do": "ask", "slot": pending.get("slot"), "doubtful": bool(pending.get("doubtful"))}
    if route == "chat":
        kind = s.get("chat_kind")
        if kind:
            return {"do": {"small_talk": "chat", "off_topic": "refuse", "unclear": "unclear", "help": "help"}[kind]}
        reply = s.get("reply") or ""                             # the previous design had no chat_kind
        if reply in chat_agent.REFUSAL.values():
            return {"do": "refuse"}
        if reply in getattr(chat_agent, "HELP", {}).values():
            return {"do": "help"}
        return {"do": "unclear" if "unclear" in (s.get("route_reason") or "") else "chat"}
    results = s.get("results") or ([s["result"]] if s.get("result") else [])
    return {"do": "answer", "topics": [r["topic"] for r in results],
            "args": [r.get("arguments") or {} for r in results]}


def same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return a == b


def topics_match(expected, got):
    """Each expected topic (a name, or a list of accepted names) matches a different answered topic."""
    if len(expected) != len(got):
        return False
    left = list(got)
    for e in expected:
        accepted = e if isinstance(e, list) else [e]
        hit = next((t for t in left if t in accepted), None)
        if hit is None:
            return False
        left.remove(hit)
    return True


def check(expect, did, conv_lang):
    """-> list of the problems (empty = the turn is right)."""
    problems = []
    want = expect["do"]
    ok_do = did["do"] == want or (want == "unclear" and did["do"] == "help")
    if not ok_do:
        problems.append(f"did {did['do']}, expected {want}")
    elif want == "ask" and expect.get("slot") and did.get("slot") != expect["slot"]:
        problems.append(f"asked {did.get('slot')}, expected {expect['slot']}")
    elif want == "answer":
        if not topics_match(expect["topics"], did["topics"]):
            problems.append(f"answered {did['topics']}, expected {expect['topics']}")
        for k, v in expect.get("args", {}).items():
            if not any(k in a and same(a[k], v) for a in did["args"]):
                seen = [a.get(k) for a in did["args"]]
                problems.append(f"{k}={seen[0] if len(seen) == 1 else seen}, expected {v}")
    if expect.get("lang") and conv_lang != expect["lang"]:
        problems.append(f"language {conv_lang}, expected {expect['lang']}")
    return problems


def short(did):
    if did["do"] == "answer":
        parts = []
        for t, a in zip(did["topics"], did["args"]):
            parts.append(f"{t}(" + ", ".join(f"{k}={v}" for k, v in a.items()) + ")")
        return "answer " + " + ".join(parts)
    if did["do"] == "ask":
        return f"ask {did['slot']}" + (" (doubtful place)" if did.get("doubtful") else "")
    return did["do"]


def summary(turns, convs):
    def rate(xs):
        return sum(xs) / len(xs) if xs else None
    out = {}
    for key in ["all", *LANGS]:
        ts = [t for t in turns if key == "all" or t["lang"] == key]
        ids = {c["id"] for c in convs if key == "all" or c["lang"] == key}
        conv_ok = [all(t["ok"] for t in ts if t["conv"] == i) for i in ids]
        out[key] = {"turns": len(ts), "turn_accuracy": rate([t["ok"] for t in ts]),
                    "conversations": len(ids), "conversation_accuracy": rate(conv_ok)}
    secs = sorted(t["seconds"] for t in turns)
    out["speed"] = {"mean_s": statistics.mean(secs), "median_s": statistics.median(secs),
                    "p95_s": secs[min(len(secs) - 1, int(0.95 * len(secs)))]}
    return out


def pct(x):
    return "-" if x is None else f"{x:.1%}"


def write_report(run, cfg, metrics, turns):
    L = [f"# Conversations ({cfg['understanding']} understanding) - run {run.id}", "",
         f"git commit: {git_commit()}  ·  model: `{cfg['model']}`  ·  today: {cfg['today']}  ·  "
         f"config: [config.yaml](config.yaml)  ·  every turn: [turns.jsonl](turns.jsonl)", "",
         "A turn is right when the bot did what was expected (answered the right subject(s) with the right values, "
         "asked for the right information, refused, chatted...). A conversation is right when all its turns are.", "",
         "| | turns | turn accuracy | conversations | conversation accuracy |", "|---|---|---|---|---|"]
    for key in ["all", *LANGS]:
        m = metrics[key]
        L.append(f"| {key} | {m['turns']} | {pct(m['turn_accuracy'])} | {m['conversations']} | "
                 f"{pct(m['conversation_accuracy'])} |")
    s = metrics["speed"]
    L += ["", f"Speed (understanding + routing + tools, answer writing excluded): mean {s['mean_s']:.2f} s, "
              f"median {s['median_s']:.2f} s, 95% under {s['p95_s']:.2f} s per message.", "",
          "## Every turn", "", "| conv | message | expected | the bot did | why (route reason) | |", "|---|---|---|---|---|---|"]
    for t in turns:
        exp = t["expect"]
        e = exp["do"] + (f" {exp.get('slot')}" if exp.get("slot") else "") + \
            (f" {exp['topics']} {exp.get('args', {})}" if exp["do"] == "answer" else "")
        mark = "✅" if t["ok"] else "❌ " + "; ".join(t["problems"])
        L.append(f"| {t['conv']} | {t['user']} | {e} | {t['did_short']} | {t['reason']} | {mark} |".replace("\n", " "))
    run.save_text("report.md", "\n".join(L) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--understanding", choices=["llm", "rules"], help="default: the config's")
    parser.add_argument("--conversations", help="another conversation file (default: the config's)")
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.understanding:
        cfg["understanding"] = args.understanding
    if args.conversations:
        cfg["conversations"] = args.conversations
    cfg["today"] = str(cfg["today"])

    from src.pipeline import chat_agent, responder
    from src.pipeline.graph import build_graph
    from src.pipeline.state import Context, new_turn
    chat_agent.chat_stream = responder.chat_stream = no_writer          # answer writing: the fallbacks

    run = Run("conversations", log_name="evaluate.log")
    run.save_text("config.yaml", yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    run.log(f"run {run.id} | {cfg['model']} | understanding: {cfg['understanding']} | git {git_commit()}")
    convs = load_conversations(cfg["conversations"])
    run.log(f"{len(convs)} conversations, {sum(len(c['turns']) for c in convs)} messages")

    context_args = {"today": date.fromisoformat(cfg["today"]), "llm_model": cfg["model"]}
    if "understanding" in Context.__dataclass_fields__:
        context_args["understanding"] = cfg["understanding"]
    elif cfg["understanding"] != "rules":
        raise SystemExit("this version of the bot has no LLM understanding: use --understanding rules")
    context = Context(**context_args)
    app = build_graph()
    app.invoke(new_turn("hello"), {"configurable": {"thread_id": "__warm_up__"}}, context=context)   # loads models

    turns = []
    for c in convs:
        config = {"configurable": {"thread_id": c["id"]}}
        for i, t in enumerate(c["turns"], 1):
            start = time.perf_counter()
            s = app.invoke(new_turn(t["user"]), config, context=context)
            seconds = time.perf_counter() - start
            did = what_the_bot_did(s)
            problems = check(t["expect"], did, s.get("conv_lang"))
            turns.append({"conv": c["id"], "turn": i, "lang": c["lang"], "note": c.get("note"), "user": t["user"],
                          "expect": t["expect"], "did": did, "did_short": short(did), "ok": not problems,
                          "problems": problems, "reason": s.get("route_reason"),
                          "understood": s.get("understood"), "seconds": round(seconds, 2)})
            run.log(f"{c['id']}.{i} {'OK ' if not problems else 'BAD'} {t['user'][:45]:45s} -> {short(did)[:70]}"
                    + (f"   [{'; '.join(problems)}]" if problems else ""))

    metrics = summary(turns, convs)
    with open(run.dir / "turns.jsonl", "w", encoding="utf-8") as f:
        for t in turns:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    run.save_json("metrics.json", {"run": run.id, "git_commit": git_commit(), "config": cfg, **metrics})
    write_report(run, cfg, metrics, turns)
    a = metrics["all"]
    run.log(f"turn accuracy {pct(a['turn_accuracy'])} | conversation accuracy {pct(a['conversation_accuracy'])} | "
            f"{metrics['speed']['mean_s']:.2f} s per message")
    run.log(f"report: {run.relative('report.md')}")


if __name__ == "__main__":
    main()
