"""The chatbot's entry point: the only thing the UI needs.

    from src.pipeline.chatbot import warm_up, stream_query, handle_query
    warm_up()                                             # once, when the app starts (loads every model)
    for kind, value in stream_query("hotel in djerba", thread_id="user-1"):
        ...                                               # ("token", piece) / ("replace", text) / ("done", (reply, debug))
    reply, debug = handle_query("tomorrow", thread_id="user-1")   # same, without streaming

It wraps the graph (src/pipeline/graph.py): builds it ONCE, starts a turn with new_turn(), passes today's date
(Context), forwards the streamed words, and collects the debug info for the UI's side panel.

Memory: the graph's checkpointer keeps ONE SEPARATE memory per conversation (thread_id). A new thread_id starts
empty; conversations never see each other. The graph is built once because the checkpointer lives inside it:
rebuilding it would empty every conversation's memory. InMemorySaver = RAM only: restarting the app forgets all.
"""
import time
from datetime import date
from functools import lru_cache

from src.pipeline.graph import build_graph
from src.pipeline.state import Context, new_turn


@lru_cache(maxsize=1)
def get_app():
    return build_graph()                       # built once: its checkpointer holds one memory per thread_id


def warm_up():
    """Send one message through the whole graph so every model is loaded (~15 s once) before real users arrive.
    It uses its own throwaway conversation, so no real conversation is affected."""
    t = time.perf_counter()
    handle_query("hello", thread_id="__warm_up__")
    return time.perf_counter() - t


def debug_info(s, total_seconds, first_word_seconds, steps=()):
    """What the UI shows under "Thinking…": what each stage understood and decided, how long it took,
    every step (node + what it wrote) and the complete state of the graph after the turn."""
    results = s.get("results") or []
    u = s.get("understood")
    return {
        "language": f"{s.get('lang')} ({s.get('lang_confidence', 0):.0%})",
        "conversation_language": s.get("conv_lang"),
        "understood": (f"{u['kind']}" + (f" · {u['subject']}" if u.get("subject") else "")
                       + (f" + {u['subject2']}" if u.get("subject2") else "")) if u else "rules only (no Mistral reading)",
        "travel": {True: "travel", False: "other", None: "unknown"}[s.get("is_travel")],
        "subcategory": f"{s.get('subcategory')} ({s.get('sub_confidence', 0):.0%})",
        "places": [f"{p['text']} -> {p['canonical']} ({p['kind']}, {p['role']}, {p['status']})" for p in s.get("places", [])],
        "dates": [f"{d['text']} -> {d.get('date')}" for d in s.get("dates", [])],
        "route": s.get("route"),
        "route_reason": s.get("route_reason"),
        "memory": {"topic": s.get("topic"), "slots": s.get("slots"), "pending": s.get("pending"),
                   "misunderstood": s.get("misunderstood")},
        "tools": [{"name": r.get("tool"), "arguments": r.get("arguments"), "defaults_used": r.get("defaults_used"),
                   "data": r.get("data")} for r in results] or None,
        "reply_checks": s.get("reply_checks") or None,
        "timings_s": {**{k: round(v, 3) for k, v in (s.get("timings") or {}).items()},
                      "first_words": round(first_word_seconds, 2) if first_word_seconds else None,
                      "total": round(total_seconds, 2)},
        "steps": list(steps),                  # [{"node", "wrote", "at_s"}] in the order the nodes finished
        "state": dict(s),                      # the whole LangGraph state after the turn (card + memory + reply)
    }


def stream_query(text, thread_id, today=None):
    """Run one user message. Yields:
        ("step", {"node", "wrote", "at_s"})   each time a node finishes (what it wrote into the state)
        ("token", piece)                      while Mistral writes
        ("replace", text)                     if the reply is replaced by a fallback
        ("done", (reply, debug))              at the end
    """
    app = get_app()
    config = {"configurable": {"thread_id": thread_id}}
    context = Context(today=today or date.today())
    t0, first, state, steps = time.perf_counter(), None, None, []
    # subgraphs=True: also report the nodes INSIDE the Understanding agent. Each item is then
    # (namespace, mode, chunk); namespace () = the main graph, ("understanding:<id>",) = inside the subgraph.
    for ns, mode, chunk in app.stream(new_turn(text), config, context=context, subgraphs=True,
                                      stream_mode=["custom", "values", "updates"]):
        if mode == "custom" and "token" in chunk:
            first = first or time.perf_counter() - t0
            yield "token", chunk["token"]
        elif mode == "custom" and "replace" in chunk:
            yield "replace", chunk["replace"]
        elif mode == "updates":                # {node: what it wrote}
            for node, wrote in chunk.items():
                if not ns and node == "understanding":
                    continue                   # the subgraph's summary: its 4 nodes were already reported
                step = {"node": f"{ns[0].split(':')[0]}:{node}" if ns else node, "wrote": wrote,
                        "at_s": round(time.perf_counter() - t0, 2)}
                steps.append(step)
                yield "step", step
        elif mode == "values" and not ns:
            state = chunk                      # the state after each step; the last one is the final state
    yield "done", (state.get("reply") or "", debug_info(state, time.perf_counter() - t0, first, steps))


def handle_query(text, thread_id, today=None):
    """Same as stream_query, without streaming: returns (reply, debug)."""
    for kind, value in stream_query(text, thread_id, today):
        if kind == "done":
            return value


if __name__ == "__main__":
    # Quick check:  python -m src.pipeline.chatbot
    import json
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"warm-up: {warm_up():.1f} s")
    for msg in ["je cherche un hôtel à jerba", "vendredi, 3 nuits"]:
        print(f"\nUSER: {msg}\nBOT:  ", end="", flush=True)
        for kind, value in stream_query(msg, thread_id="demo"):
            if kind == "token":
                print(value, end="", flush=True)
            elif kind == "replace":
                print(f"\n[replaced]\n{value}", end="")
            elif kind == "done":
                reply, debug = value
                if debug["route"] == "clarifier":
                    print(reply, end="")
                print("\nDEBUG:", json.dumps({k: v for k, v in debug.items() if k not in ("tools", "steps", "state")},
                                             ensure_ascii=False, indent=1))
