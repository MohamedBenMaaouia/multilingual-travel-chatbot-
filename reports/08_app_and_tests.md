# Report 8 — The application and the tests

This report covers the two remaining parts: the **application** a user chats with (Module 6), and the **tests**
that check every part of the project automatically.

---

## Part 1 — The application

| | |
|---|---|
| Back end | **FastAPI**: the bot behind an HTTP API, answers **streamed** word by word |
| Front end | **Streamlit**: the chat page, a client of the API |
| Feedback | 👍 / 👎 under each answer, saved in **SQLite** |

### 1. Two separate programs

```
 Browser ──▶ Streamlit page (src/app/ui.py, port 8501)
                │  HTTP requests
                ▼
           FastAPI (src/app/api.py, port 8000) ──▶ the LangGraph bot + the models + Mistral (Ollama)
                │
                ▼
           SQLite file (data/feedback/feedback.sqlite)
```

The page **never imports the bot**: it only sends HTTP requests, exactly like a website or a mobile app would. So
the page could be replaced later without changing the bot, and several clients could use the same bot.

### 2. The API (FastAPI)

| Address | What it does |
|---|---|
| `GET /health` | is the API ready? (and how long loading the models took) |
| `POST /chat` | sends a message `{"message", "thread_id"}`; the answer comes back **streamed** |
| `GET /graph` | the nodes and arrows of the LangGraph graph (the page draws it) |
| `POST /feedback` | saves a 👍 / 👎 |
| `GET /feedback/summary` | the counts of 👍 and 👎 |

**Warm-up.** When the API starts, it sends one "hello" through the whole graph, so every model is loaded (about
15 s) **before** the first user arrives.

**Streaming (server-sent events).** Mistral writes about 9 words per second, so a full answer can take many
seconds. Instead of waiting, the API keeps the connection open and sends small events:

| Event | Meaning |
|---|---|
| `step` | a node of the graph finished (the page shows the steps live: "Understanding… Supervisor… Hotels…") |
| `token` | a piece of the answer: shown at once |
| `replace` | the answer failed a check and is replaced by the data card |
| `done` | the final answer + all the debug information |
| `error` | something crashed |

**Memory.** Each browser conversation has its own `thread_id`. The bot's memory (subject, known information, last
results) is kept in the API under that id (Report 5).

### 3. The chat page (Streamlit)

- A chat window in English or French.
- Under each answer, a **"Thinking…" box**: while the bot works, the steps of the graph appear in it live. Opened
  afterwards, it shows everything about that message: the path through the graph (drawn), the Supervisor's reason,
  what each model found, Mistral's reading, the tool called and its inputs, the checks of the answer, the memory,
  and the time of each step. This makes the whole system **explainable**: you can see why the bot answered what it
  answered.
- 👍 / 👎 buttons under each answer.

### 4. Feedback (SQLite)

SQLite is a whole database in one file, built into Python (no server). One row per rated answer: conversation,
turn, time, rating, the user's message and the bot's reply. Changing the vote updates the row instead of adding
one, so the counts are the real numbers. This supports the brief's **human evaluation** (target: ≥ 3.5 / 5 on 30
queries), which is still to be done.

### 5. How to run it

From the project folder, with the project's Python, in two terminals:

```
python -m uvicorn src.app.api:app --port 8000
python -m streamlit run src/app/ui.py          → open http://localhost:8501
```

Ollama must be installed with the `mistral:7b-instruct` model (the API starts the Ollama server itself if needed).

---

## Part 2 — The tests

The project has **292 automatic tests + 9 slow end-to-end tests**, all passing. They are run with `pytest`:

```
pytest            # the 292 normal tests
pytest -m slow    # the 9 end-to-end tests with the real Mistral (a few minutes)
```

All tests use a fixed "today" (Wednesday 25 November 2026), so dates like "tomorrow" always give the same result.

### What each test file checks

| File | Tests | What it checks |
|---|---|---|
| `test_tools.py` | 25 | the 11 data tools (seasons, prices, timetables, unknown cities) |
| `test_rules.py` | 24 | the NER rules: canonical places, dates, amounts, people, date ranges, typos |
| `test_models.py` | 7 | the 4 models load and answer correctly on clear examples |
| `test_training.py` | 7 | the training scripts run end to end on a tiny sample (the NER one with a tiny random model, no download) |
| `test_travel_filter.py` | 9 | the travel filter versions |
| `test_interpreter.py` | 9 | the understanding call: its format, its examples (none taken from the evaluation sets) |
| `test_supervisor.py` | 23 | the Supervisor's fallback rules (when Mistral fails) |
| `test_supervisor_checks.py` | 24 | the Supervisor's checks on Mistral's reading (Mistral's answer is written by hand in each test) |
| `test_refiner.py` | 6 | cheaper, best rated, facility, earlier... |
| `test_experts.py` | 6 | the experts' defaults and tool inputs |
| `test_replies.py` | 25 | the Responder: dates in words, the numbers check, the weekday check, the data card, two answers |
| `test_scenarios.py` | 22 | whole conversations through the graph, with a fake Mistral |
| `test_end_to_end.py` | 7 | the whole bot with the real Mistral (slow) |

(Some test functions run several cases each, so the number of tests run is larger than the number of functions.)

**Fake Mistral.** Most tests replace Mistral with a fake that answers instantly with a fixed text. This makes the
tests fast and exact: they check **our code's** decisions, not Mistral's mood. The slow tests then check the real
thing.

### Why tests matter here

- Bugs found during the project were turned into tests, so they cannot come back unnoticed.
- When the workflow was rebuilt (v3), the tests showed immediately what still worked and what broke.
- They make the numbers of the reports **reproducible**: the same code, the same seed, the same results.

**Files:** `src/app/api.py`, `src/app/ui.py`, `src/app/feedback.py`, `.streamlit/config.toml` (page theme),
`tests/` (all tests), `pytest.ini` (test settings).
