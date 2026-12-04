"""Module 6 - the chat page (Streamlit). A CLIENT of the API: it never imports the bot, it only sends HTTP
requests to src/app/api.py, exactly like a website or a mobile app would. Replacing this page later changes
nothing in the bot.

Start the API first, then the page (two terminals, from the repo root, with the venv's Python):
    python -m uvicorn src.app.api:app --port 8000
    python -m streamlit run src/app/ui.py              -> open http://localhost:8501

Every bot answer starts with a "Thinking…" box: while the bot works, the graph's steps appear in it live (each
node, as soon as it finishes). When the answer is ready, the box closes; click it to see everything about that
message: the steps, the graph with the path it took, the memory, the tool call and the whole LangGraph state.

Reminder - how Streamlit works: the whole script runs again from the top on every action (message sent, 👍
clicked). What must survive is kept in st.session_state (one per browser tab): the conversation id and the
messages to redraw. The BOT's memory (topic, slots, pending) is not here: it is in the API, under the thread_id.
"""
import base64
import json
import os
import uuid
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

API = os.environ.get("CHATBOT_API", "http://127.0.0.1:8000")
BACKGROUND = Path(__file__).resolve().parent / "static" / "pixel_plane.png"   # made by make_background.py
EXPERTS = {"flights", "hotels", "destination", "money", "local_transport"}

st.set_page_config(page_title="Travel assistant", page_icon="✈️")


# ================================================================ look: blue theme + pixel plane behind the chat
# (colours: .streamlit/config.toml, a light and a dark theme). Streamlit has no setting for a background picture,
# so a little CSS is added: the pixel plane (already see-through, as base64 text) centred behind the chat, fixed
# while scrolling. "!important" = the theme's own colours, applied a moment after the page loads, must not paint
# over the picture (that is what made it disappear). Bubbles are see-through + blurred, so they work in both themes.

def add_style():
    picture = base64.b64encode(BACKGROUND.read_bytes()).decode()
    st.html(f"""<style>
    [data-testid="stAppViewContainer"] {{
        background-image: url("data:image/png;base64,{picture}") !important;
        background-repeat: no-repeat !important;
        background-position: center 55% !important;
        background-attachment: fixed !important;
        background-size: auto 80vh !important;     /* the plane fills 80% of the window's height */
        image-rendering: pixelated;
    }}
    [data-testid="stMain"], [data-testid="stHeader"], [data-testid="stBottom"],
    [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {{
        background: transparent !important;          /* let the plane show through these layers */
    }}
    [data-testid="stChatMessage"] {{
        background: rgba(120, 160, 230, .16) !important;
        backdrop-filter: blur(4px);
        border: 1px solid rgba(79, 140, 255, .45); border-radius: 14px;
    }}
    </style>""")


# ================================================================ talking to the API

def api_is_up():
    try:
        return httpx.get(f"{API}/health", timeout=2).json()
    except httpx.HTTPError:
        return None


@st.cache_data
def graph_structure():
    """Nodes and arrows of the real graph (asked once to the API, then kept)."""
    return httpx.get(f"{API}/graph", timeout=10).json()


def read_events(lines):
    """Server-sent events -> (event, data). Each event = 'event: <kind>' + 'data: <json>' + an empty line."""
    event = None
    for line in lines:
        if line.startswith("event: "):
            event = line[len("event: "):]
        elif line.startswith("data: "):
            yield event, json.loads(line[len("data: "):])


def send_feedback(message):
    """Called by Streamlit when a 👍/👎 is clicked (on_change)."""
    rating = st.session_state[message["feedback_key"]]          # 1 = 👍, 0 = 👎, None = un-clicked
    if rating is None:
        return
    try:
        httpx.post(f"{API}/feedback", timeout=5, json={
            "thread_id": st.session_state.thread_id, "turn": message["turn"], "rating": rating,
            "user_message": message["user_message"], "bot_reply": message["text"], "debug": message["debug"]})
        st.toast("Thanks for your feedback!")
    except httpx.HTTPError:
        st.toast("Feedback not saved: the API did not answer.")


def md(text):
    return text.replace("$", "\\$")        # Streamlit reads $...$ as maths formulas: show dollar signs as text


# ================================================================ "Thinking…": one line per step

def describe(node, w):
    """A short sentence for what a node did, from what it wrote into the state."""
    name = node.split(":")[-1]
    if name == "language":
        return f"{w.get('lang')} ({w.get('lang_confidence', 0):.0%})"
    if name == "entities":
        parts = [f"{p['text']} → {p['canonical']} ({p['kind']}, {p['role']}, {p['status']})" for p in w.get("places", [])]
        parts += [f"{d['text']} → {d.get('date')}" for d in w.get("dates", [])]
        parts += [f"{c['amount'] if c['amount'] is not None else ''} {c['code']}".strip() for c in w.get("currencies", [])]
        parts += [f"{n} {unit}" for unit, n in w.get("counts", {}).items()]
        parts += w.get("airlines", [])
        return ", ".join(parts) or "no place, date, amount or airline"
    if name == "classifier":
        top2 = w.get("top2") or []
        second = f" · then {top2[1][0]} ({top2[1][1]:.0%})" if len(top2) > 1 else ""
        return f"{w.get('subcategory')} ({w.get('sub_confidence', 0):.0%}){second}"
    if name == "interpreter":
        u = w.get("understood")
        if not u:
            return {True: "travel", False: "not travel (OTHER)", None: "no reading (Mistral failed): rules only"}[w.get("is_travel")]
        subjects = " + ".join(s for s in (u.get("subject"), u.get("subject2")) if s)
        return f"Mistral reads: **{u['kind']}**" + (f" · {subjects}" if subjects else "")
    if name == "supervisor":
        return f"route → **{w.get('route')}** · {w.get('route_reason')}"
    if name == "clarifier":
        return f"asks: “{w.get('reply')}”"
    if name == "chat":
        return "Mistral wrote a short reply" if w.get("timings", {}).get("chat_agent", 0) > 0.5 else "fixed reply"
    if name in EXPERTS or name == "refine":
        r = (w.get("results") or [{}])[0]
        args = ", ".join(f"{k}={v}" for k, v in (r.get("arguments") or {}).items())
        return f"`{r.get('tool')}({args})` → found: {(r.get('data') or {}).get('found')}"
    if name == "responder":
        return f"answer written · checks: {w.get('reply_checks')}"
    return ""


def step_line(step):
    seconds = sum((step["wrote"].get("timings") or {}).values())
    return f"✓ **{step['node'].split(':')[-1]}** · {describe(step['node'], step['wrote'])} · _{seconds:.2f} s_"


# ================================================================ the graph, with the path of this message

def graph_dot(graph, steps):
    """Graphviz text for our graph. Nodes and arrows this message went through are blue, the rest grey."""
    visited = {s["node"] for s in steps} | {"__start__", "__end__", "understanding:__start__", "understanding:__end__"}

    def node(n):
        label = {"__start__": "START", "__end__": "END"}.get(n.split(":")[-1], n.split(":")[-1])
        shape = "point" if n.startswith("understanding:__") else "oval" if n in ("__start__", "__end__") else "box"
        style = 'fillcolor="#1f6feb", fontcolor="white", color="#0b2545", penwidth=2' if n in visited \
            else 'fillcolor="#f4f8fd", fontcolor="#7b8794", color="#c3d3e6"'
        return f'"{n}" [label="{label}", shape={shape}, {style}];'

    lines = ['digraph G {', 'bgcolor="transparent"; rankdir=TB; nodesep=0.25; ranksep=0.35;',
             'node [style="rounded,filled", fontname="Helvetica", fontsize=11, width=0.2, height=0.3];',
             'subgraph cluster_understanding { label="Understanding agent"; fontname="Helvetica"; fontsize=10;'
             ' style="rounded,dashed"; color="#7fb0ff"; fontcolor="#1f6feb";']
    lines += [node(n) for n in graph["nodes"] if n.startswith("understanding:")]
    lines.append("}")
    lines += [node(n) for n in graph["nodes"] if not n.startswith("understanding:")]
    for e in graph["edges"]:
        on_path = e["source"] in visited and e["target"] in visited
        style = 'color="#1f6feb", penwidth=2.5' if on_path else 'color="#c3d3e6"'
        if e["conditional"] and not on_path:
            style += ", style=dashed"                 # dashed = a possible choice of the Supervisor, not taken
        lines.append(f'"{e["source"]}" -> "{e["target"]}" [{style}];')
    lines.append("}")
    return "\n".join(lines)


# ================================================================ everything about one message (inside "Thinking…")

def memory_lines(d):
    """The same summary as in our test scripts."""
    s = d["state"]
    return (f"route:   {s.get('route')}   <- {s.get('route_reason')}\n"
            f"memory:  topic={s.get('topic')} slots={s.get('slots')} pending={s.get('pending')} "
            f"lang={s.get('conv_lang')}")


def show_details(d):
    steps, state = d.get("steps", []), d.get("state", {})
    t_steps, t_graph, t_memory, t_tool, t_state = st.tabs(
        ["🧭 Steps", "🗺️ Graph", "🧠 Memory", "🔧 Tool & checks", "📦 Full state"])
    with t_steps:
        for step in steps:
            st.markdown(step_line(step))
            st.json(step["wrote"], expanded=False)          # exactly what the node wrote into the state
    with t_graph:
        st.graphviz_chart(graph_dot(graph_structure(), steps), width="stretch")
        st.caption("Blue = the path of this message. Dashed = other possible choices of the Supervisor.")
    with t_memory:
        st.code(memory_lines(d), language=None, wrap_lines=True)
        st.markdown("**Memory kept between messages**")
        st.json({k: state.get(k) for k in ("conv_lang", "topic", "slots", "pending", "misunderstood")})
        st.markdown("**Last results** (for \"anything cheaper?\")")
        st.json(state.get("last_results"), expanded=False)
        st.markdown("**Conversation history**")
        st.json(state.get("history", []), expanded=False)
    with t_tool:
        for tool in d.get("tools") or []:
            st.markdown(f"**Tool:** `{tool['name']}`")
            st.json({k: v for k, v in tool.items() if k != "name"}, expanded=2)
        if not d.get("tools"):
            st.markdown("No tool for this message (clarifier or chat).")
        if d.get("reply_checks"):
            st.markdown("**Reply checks**")
            st.json(d["reply_checks"])
        st.markdown("**Time per step** (seconds)")
        st.dataframe(pd.Series(d["timings_s"], name="seconds").dropna(), width="stretch")
    with t_state:
        st.json(state, expanded=1)                          # the whole LangGraph state after this message


def status_label(d):
    return f"Thought for {d['timings_s']['total']} s · route: {d['route']}"


# ================================================================ memory of this browser tab

def new_conversation():
    st.session_state.thread_id = uuid.uuid4().hex                # a new id = an empty memory in the bot
    st.session_state.messages = []


if "thread_id" not in st.session_state:
    new_conversation()
messages = st.session_state.messages
add_style()

status = api_is_up()
if status is None:
    st.error(f"The chatbot API is not running at {API}.\n\nStart it in another terminal (from the repo root) and "
             "wait for 'Application startup complete' (the models load in ~15 s), then refresh this page:\n\n"
             "`C:\\Users\\medbe\\venvs\\travel-chatbot\\Scripts\\python.exe -m uvicorn src.app.api:app --port 8000`")
    st.stop()

with st.sidebar:
    st.button("🆕 New conversation", on_click=new_conversation, width="stretch")
    st.caption("Click **Thought for… s** above an answer to see everything the bot did for it: the steps, "
               "the graph with its path, the memory, the tool call and the full state.")
    st.caption(f"API: {API} · warm-up {status['warm_up_s']} s · conversation {st.session_state.thread_id[:8]}")


# ================================================================ the conversation

st.title("✈️ Travel assistant")
st.caption("English · Français — flights, hotels, weather, visas, money, local transport")

for m in messages:                                               # redraw everything so far (every rerun)
    with st.chat_message(m["role"], avatar="🧳" if m["role"] == "user" else "✈️"):
        if m["role"] == "assistant" and m["debug"]:
            with st.status(status_label(m["debug"]), state="complete", expanded=False):
                show_details(m["debug"])
        st.markdown(md(m["text"]))
        if m["role"] == "assistant" and m["debug"]:
            st.feedback("thumbs", key=m["feedback_key"], on_change=send_feedback, args=(m,))

if text := st.chat_input("Ask about your trip…"):               # None unless the user just sent something
    with st.chat_message("user", avatar="🧳"):
        st.markdown(md(text))
    with st.chat_message("assistant", avatar="✈️"):
        thinking = st.status("Thinking…", expanded=True)        # the steps appear here live
        box = st.empty()                                         # the answer, rewritten while it streams
        shown, reply, debug = "", "", None
        try:
            with httpx.stream("POST", f"{API}/chat", json={"message": text, "thread_id": st.session_state.thread_id},
                              timeout=httpx.Timeout(10, read=300)) as response:
                response.raise_for_status()
                for event, data in read_events(response.iter_lines()):
                    if event == "step":                          # a node finished: one more line in "Thinking…"
                        thinking.markdown(step_line(data))
                    elif event == "token":                       # a new piece of the answer: show it at once
                        shown += data["text"]
                        box.markdown(md(shown) + " ▌")
                    elif event == "replace":                     # fallback / data card: replace what is shown
                        shown = data["text"]
                        box.markdown(md(shown))
                    elif event == "done":
                        reply, debug = data["reply"], data["debug"]
                    elif event == "error":
                        reply = f"⚠️ Error in the bot: {data['message']}"
        except httpx.HTTPError as error:
            reply = f"⚠️ The API did not answer: {error}"
        thinking.update(label=status_label(debug) if debug else "Stopped", state="complete" if debug else "error",
                        expanded=False)
    turn = sum(m["role"] == "assistant" for m in messages)
    messages.append({"role": "user", "text": text})
    messages.append({"role": "assistant", "text": reply, "debug": debug, "turn": turn, "user_message": text,
                     "feedback_key": f"fb_{st.session_state.thread_id}_{turn}"})
    st.rerun()                                                   # redraw the page with the tabs and the 👍/👎
