# CLAUDE.md

Guidance for Claude Code when working in this repository.
The full spec is in [.claude/PROJECT_PLAN.md](.claude/PROJECT_PLAN.md). Read it when you need details. This file holds the rules and facts that apply in every session; where they differ, this file wins.

## What this project is

A **text-to-text multilingual travel agency chatbot**, built as an academic project for an AI engineering degree. It will never be deployed commercially. The user asks a travel question and the bot answers **in the same language** as the question. The agency sells trips to and from Tunisia: Tunisian cities, the Tunisian dinar (TND) and Tunisian passport rules are part of the travel data.

**2 languages only** (use these exact label strings everywhere): `en` (English) · `fr` (French).

A third language (Tunisian Arabizi) was removed completely on 2026-12-03 by the user's firm decision: don't bring it back or propose it.

Out of scope: any other language, payment, real bookings, voice.

## Hard rules (these override anything in the original brief)

1. **No real external data APIs.** Never call OpenWeatherMap, ExchangeRate-API, flight or hotel APIs. All travel data comes from generated files in `data/mock_api/`, served through mock functions with API-like signatures so they could be swapped for real providers later.
2. **Local LLM only:** Ollama with `mistral:7b-instruct`. No paid or hosted LLM APIs.
3. **Transformer fine-tuning runs on Google Colab**, but the training code is a **script in the repo**; the Colab notebook is only a thin launcher (clone, install, run the script, download the model into `models/`). Everything else (sklearn, inference, the app) runs locally.
4. **Training is done the "slim professional" way (decided by the user, 2026-12-03), not in notebooks:** one script per model + a small YAML config with every setting; each run writes its own folder `runs/<model>/<date-time>/` (config, `metrics.json`, `report.md` with tables + figures, log). Pretrained models we only use (no training) get an evaluation script in the same style. Deliberately NOT used (overkill): DVC, MLflow, Optuna, model registry, CI. Old training notebooks are deleted **each together with its replacement** (01 → lid.176 step ✅, 02 → travel filter evaluation script ✅, 03 → MLP script ✅, 04 → NER script + launcher ✅). `notebooks/quick_test.ipynb` tries every trained model and the whole bot by hand (loads them, trains nothing, writes no file; today fixed to 2026-11-25 so its saved outputs never change). The brief separately asks for a **double-annotation sample (~100 rows) with an agreement rate**; that is a small evaluation task for later.
5. **No timelines and no formal methodology** (ignore CRISP-DM and any schedule in the original brief).
6. **Ask, don't decide silently**, when a choice is the user's to make (see "Decisions" below).

## How to work with the user

- They are a 2nd-year AI engineering student who is comfortable with Python and ML basics. **Explain what each piece does and why, in plain language**, before or while writing it. They want to understand the whole thing, not just receive code.
- Build **step by step**; each step's plan is approved by the user before it starts. Don't jump ahead.
- Keep code **simple and readable**. Don't over-engineer: no unnecessary abstractions, frameworks or config layers.
- **Reproducibility:** fix random seeds (use `42` unless there's a reason not to) and log metrics to files so the numbers in the report can be regenerated.

## Hardware and environment

- Windows 11, PowerShell, Python 3.11. Git repo (branch `main`), pushed to GitHub: `https://github.com/MohamedBenMaaouia/multilingual-travel-chatbot-.git` (remote `origin`).
- **Virtual environment (use it for everything):** `C:\Users\medbe\venvs\travel-chatbot`, deliberately **outside OneDrive** so OneDrive doesn't sync thousands of package files. Run scripts with `C:\Users\medbe\venvs\travel-chatbot\Scripts\python.exe -m src....`. Packages are pinned in `requirements.txt`; add new ones there with exact versions. **numpy is pinned < 2** because fastText's `predict()` breaks with numpy 2. The Jupyter kernel is registered as **"Python (travel-chatbot)"**, and `.vscode/settings.json` (gitignored, machine-specific) points VS Code to the venv.
- **Local GPU: RTX 2050, 4 GB VRAM**: too weak for transformer fine-tuning and too small to fully hold a 7B model (Mistral runs ~56% on CPU).
- Only **~28 GB free** on C:. The user does **not** want to download more models for now. Available: Ollama `mistral:7b-instruct` (4.4 GB, the project's LLM) and `qwen2.5:14b` (9 GB, not used); Hugging Face cache: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (not used).
- Ollama listens on **`http://127.0.0.1:11434`**: use `127.0.0.1`, not `localhost` (can resolve to IPv6 and fail). `src/llm/ollama_client.py` starts `ollama serve` itself if the server is down.

## Architecture (Module 5: LangGraph, agentic)

- **Orchestrator = LangGraph, agentic (decided by the user).** The user wants the agentic workflow used well: specialist agents, robust state management, scenario handling for unpredictable users, and LLM orchestration where it adds value. **Current design: v3 (2026-12-04, built at the user's request "the most powerful workflow"), explained for humans in `docs/workflow_explained.md`** (no code; diagrams, every check, worked conversations, measured results). `docs/agentic_architecture.md` = the previous v2.1, kept as design history. Learning guide: `docs/langgraph_guide.md` (features verified on LangGraph 1.2.24; node `timeout` works only on async nodes).
- 4 stages, graph in `src/pipeline/graph.py`:
  ① **Understanding** (`understanding.py`, subgraph): language (lid.176) ∥ NER + rules, then classifier ∥ **interpreter** (`interpreter.py`, the **Conversation Understanding call**: Mistral sees memory + the bot's last message + what NER/rules found + the message, answers forced JSON `{"kind", "subject", "subject2"}`; 9 kinds: new_request, answer, follow_up, correction, refine, two_requests, small_talk, off_topic, unclear; 11 hand-written few-shot examples, none from train/val/test/conversation sets). It REPLACED the travel-filter call (`Context.understanding = "rules"` = the previous design: filter v3 + rules, used as the baseline).
  ② **Supervisor** (`supervisor.py`, plain code): `decide_with_llm()` follows Mistral's kind unless the evidence/memory disagree (answer to the pending question wins; off_topic/unclear but classifier ≥ 0.95 (SURE, from train: 1.2% of off-topic rows) → request; small_talk/unclear with a value → follow-up; refine needs last results + an operation and no new place/date; "cheaper" + amount → new search with max_price; follow-up needs a topic, changes subject only if the classifier's top2 agrees; a value-less small-talk "follow-up" → small_talk; new-request subject = Mistral's if in the classifier's top2, else the classifier's if ≥ 0.60, else Mistral's). If the call failed: `decide_with_rules()` = old rules A/B/C. Then: chat (`chat_kind` small_talk / off_topic / unclear / help after 2 misunderstood in a row), refine, doubtful place / missing info → Clarifier (max 2 asks), else `tasks` (1 or 2).
  ③ **5 travel experts** (`experts.py`, started by `Send`, one per task, in parallel for two requests; each adds to `results`), **Refiner** (`refiner.py`: re-sorts/filters `last_results`: cheaper, best_rated, more_stars, facility, earlier, later, with_bag, direct, airline), **Clarifier** (`clarifier.py`: fixed questions, no `interrupt`), **Chat agent** (`chat_agent.py`: Mistral for small talk / unclear; FIXED refusal for off-topic and FIXED help message).
  ④ **Responder** (`responder.py`: one answer per result; dates written in words by code (DATES line, en/fr); numbers check + weekday check → data card; language flagged; `ask_after` = the question for an incomplete second request; writes `last_results`).
  Left out on purpose: more than 2 requests per message, long-term profile, ReAct planner, LLM judge.
- **The LLM decides only through checked readings:** the interpreter's kind/subject is an opinion the Supervisor checks; places, dates and amounts come only from NER + rules; facts only from the tools. **The LLM never chooses the reply language**: the conversation language comes from lid.176 + the Supervisor rule. Always have **fallback templates** in English and French.
- Entry point `src/pipeline/chatbot.py`: `warm_up()` (one "hello" through the graph, loads every model), `stream_query(text, thread_id)` (yields token / replace / done events), `handle_query(text, thread_id) -> (reply, debug)`. Memory = LangGraph checkpointer, one conversation per `thread_id` (RAM only). `debug` = language, understood (Mistral's reading), travel, subcategory, places, dates, route + reason, memory, tools (one per result), reply checks, timings.
- Measured: Mistral writes ~8.6 tokens/s (first token ~0.5 s); LLM calls are the main cost, so answers are streamed and perception runs in parallel. The brief's "< 2 s" target is not reachable on this GPU; the user accepts longer streamed answers.

## Taxonomy (5 categories × 3 subcategories)

| Category | Subcategories |
|---|---|
| `flights` | `flight_search`, `flight_price`, `baggage` |
| `accommodation` | `hotel_search`, `hotel_price`, `hotel_facilities` |
| `local_transport` | `car_rental`, `transfer_taxi`, `public_transport` |
| `destination_info` | `weather`, `activities`, `visa_documents` |
| `budget_money` | `exchange_rate`, `trip_cost`, `payment_methods` |

The classifier is **flat over the 15 subcategories**, and the category is derived from the subcategory. It is trained on `text_masked` so the model learns intent rather than city names.

## Data conventions

JSONL, one query per line:

```json
{"id": "q_000123", "text": "I need a flight to Paris tomorrow", "lang": "en",
 "is_travel": true, "category": "flights", "subcategory": "flight_search",
 "entities": [{"start": 19, "end": 24, "label": "LOC", "value": "Paris", "norm": "Paris"},
              {"start": 25, "end": 33, "label": "DATE", "value": "tomorrow", "norm": "+1d"}],
 "text_masked": "I need a flight to <LOC> <DATE>",
 "source": "template", "template_id": "...", "verified": false, "multi_intent": false}
```

- `source` ∈ `template | llm | manual`. Non-travel rows have `is_travel: false` and `category`/`subcategory` set to `null`.
- Entity spans are character offsets into `text` (end exclusive). Labels are `LOC` and `DATE` only. `norm` = canonical city or a date rule (`+1d`, `weekday:4`, `md:12-20`, `month:10`).
- **Dataset: 3,013 rows (en 1,499 / fr 1,514)**: per language ~720 template travel rows + ~560 GPT travel rows + ~230 GPT non-travel rows; ~87 rows per language × subcategory cell (slot-poor cells 77–86). Volume comes from **variety** (~18 templates per cell + GPT variations).
- **Split (decided): template-aware + stratified 70/15/15**, seed 42 → **train 2,107 / val 456 / test 450**. All rows from the same `template_id` go to the same set; GPT rows are their own group. Stratified by language × subcategory (non-travel as its own class). **Never touch the test set until final evaluation.** Anything that *learns from data* (TF-IDF vocabulary, scalers, thresholds, few-shot examples) comes from train only.
- **Preprocessing:** `src/preprocessing/normalize.py` (NFC, lowercase, straight apostrophes, spaces around punctuation; keeps digits, accents, in-word ' and -); each model normalizes its own input. `build_dataset.py` does not lowercase.
- Place names need canonical forms (jerba / Djerba → `Djerba`) to query mock data. Dates are normalized to ISO by rules + the date lexicon + `dateparser`.
- Mock data must be **realistic** (hot Djerba summers, cold Tozeur winter nights, plausible prices).

## Mock data service

`src/mock_api/service.py` = the experts' tools (plain functions reading `data/mock_api/` with lru_cache; no server): `get_weather`, `get_exchange_rate`, `search_flights(origin, destination, date=None)`, `search_hotels`, `get_visa_info` (Tunisian passport), `get_payment_info`, `get_car_rental`, `get_activities`, `get_airport_transfer`, `get_public_transport`, `get_baggage_rules`. Every result has `found` + a short `reason`. Files: `weather.csv` (43 cities × 12 months), `hotels.csv` (176 fictional hotels, prices in TND), `flights.csv` (weekly timetable), `exchange_rates.json` (1 unit → TND), `country_info.json` (19 countries + Schengen), `city_info.json` (43 cities). Generated by `src/mock_api/generate_data.py` (the info files were written by Claude, user's choice).

## Repository layout

The repo root is this folder (`travel chatbot/`).

```
configs/          # one YAML per training / evaluation script (every setting)
data/{lexicons,templates,external,generated,processed,challenge,mock_api}/
notebooks/        # thin Colab launcher (04, NER) + quick_test.ipynb; no training code
models/           # trained / downloaded models (gitignored)
runs/             # one folder per training / evaluation run (gitignored; final metrics copied to eval/metrics/)
src/{data_gen,preprocessing,lang_detect,travel_filter,classifier,ner,mock_api,llm,pipeline,app}/  + run_utils.py, labels.py
eval/metrics/     # final metrics of each model (committed)
docs/             # architecture, LangGraph guide, open issues
tests/            # unit, model, scenario, smoke-training and end-to-end tests
```

## Modules: what was chosen

| # | Module | Chosen approach (user's decision) | Metric |
|---|---|---|---|
| 1 | Language detection (en / fr) | Facebook's pretrained fastText **lid.176**, reading P(en) vs P(fr) | accuracy per language, confusion matrix |
| 2 | Travel filter | **the local LLM** (Mistral, few-shot, JSON-forced TRAVEL/OTHER) instead of the brief's One-Class SVM | P/R/F1 for non-travel, false rejection rate, per language |
| 3 | Subcategory classifier | **MLP on TF-IDF** (scikit-learn) | accuracy, macro F1 |
| 4 | NER | **XLM-RoBERTa base** token classification (Colab) + rules | entity-level P/R/F1 per label |
| 5 | Mock service + LLM + orchestrator | LangGraph, see Architecture | — |
| 6 | UI | **FastAPI** (streamed API) + **Streamlit** page, 👍/👎 to SQLite | ≥ 3.5/5 human eval on 30 queries |
| 7, 9 | Options | 9 = sentiment, 7 = multi-intent splitting | — |

**One model per module (decided by the user):** don't train two models to compare them; the brief's ≥ 2-model benchmark table is overridden. The report must state the overrides (One-Class SVM → LLM filter, one model per module) and why.

## Decisions and module details that still hold

- **Module 1:** `src/lang_detect/detect.py`: `detect_language(text) -> (en|fr, c)`, c = max(P(en), P(fr)) / (P(en) + P(fr)); `(None, 0.0)` for empty text. Evaluation: `src/lang_detect/evaluate.py`. **Supervisor rule:** the first message sets the conversation language (even unsure); afterwards only c ≥ 0.80 changes it.
- **Module 2:** the bot now uses **v4 = the Conversation Understanding call** (small_talk / off_topic = OTHER), evaluated on single messages with `--version 4` (the config's default). Earlier versions: `src/travel_filter/llm_filter.py`: `classify_travel(text, model, version=3)`; temperature 0, an unclear answer counts as travel (refusing a customer is the worst error). v1 = zero-shot baseline (one word); v3 = used by the bot: stricter definition + "greetings, thanks and acknowledgements are OTHER" + 16 few-shot examples from **train** (en/fr) + answer forced by a JSON schema `{"label": "TRAVEL"|"OTHER"}` (v2 = v3 without the greetings sentence, removed). Evaluation: `configs/travel_filter.yaml` + `src/travel_filter/evaluate.py` (`--version 1|3`) on val + `data/challenge/travel_filter_challenge.jsonl` (40 lines, user-approved). The filter judges each message alone; the Supervisor's rules A/B ignore it for follow-ups (open issue 1).
- **Module 3:** `configs/classifier.yaml` + `src/classifier/train.py` (`--grid` compares settings, saves nothing); input = `normalize(text_masked)` of travel rows; word TF-IDF + char_wb 2–5; MLP 64 neurons, alpha 0.001, early stopping on val loss. `src/classifier/classify.py`: `classify(text_masked) -> {subcategory, category, confidence, top2}`. Main confusion: flight_price ↔ flight_search.
- **Module 4:** `configs/ner.yaml` + `src/ner/train.py` (on Colab via `notebooks/04_ner_colab_launcher.ipynb`, which clones the repo, so push changes first; `--evaluate` re-checks the downloaded model on the PC). BIO labels O/B-LOC/I-LOC/B-DATE/I-DATE, original text, first-subword labelling, seqeval. `src/ner/words.py` is shared by training and the bot. `src/ner/rules.py`: `extract_slots(text, today, entities)` → places (canonical, kind city/country/region, status ok/ask/unknown, role origin/destination/location), dates (ISO), currencies + amounts (ambiguous dollar/pound follow the place's country), counts, airlines, `to_confirm`. Fuzzy places: accept ≥ 0.85, ask 0.80–0.85. `split_two_places()` cuts "tunis paris" into two known places. Ramadan / Eid are not guessed (the bot asks). **No slang list:** missing information → the bot asks. NER challenge set: places / dates outside the lexicons (`data/challenge/ner_challenge.jsonl`).
- **Module 5 defaults (experts):** origin Tunis; no flight date → weekly timetable; hotel 1 night; weather date today; to_currency TND (EUR if from TND); trip_cost = return flight × people + cheapest hotel × rooms (1 per 2 people), 7 nights, in 30 days. Responder numbers check: every number in the reply must exist in the data / arguments / defaults / user messages (0–10 and list sizes allowed), else the reply is replaced by the data card.
- **Module 6:** `src/app/api.py` (FastAPI: `/chat` streamed as server-sent events, `/feedback`, `/graph`, `/health`), `src/app/ui.py` (Streamlit client of the API, live "Thinking…" steps, debug view), `src/app/feedback.py` (SQLite, `data/feedback/`, gitignored). Start: `python -m uvicorn src.app.api:app --port 8000`, then `python -m streamlit run src/app/ui.py`.
- **Tests** (`pytest` = all but slow; `pytest -m slow` = end-to-end with real Mistral): `conftest.py` (TODAY = 2026-11-25, fixtures `ollama`, `fake_llm`), `test_tools`, `test_rules`, `test_supervisor` (rules fallback), `test_supervisor_checks` (checks on Mistral's reading), `test_interpreter`, `test_refiner`, `test_experts`, `test_replies`, `test_models`, `test_scenarios`, `test_training` (smoke training; the NER one uses a tiny random XLM-R, no download), `test_end_to_end`.
- **Conversation evaluation** (Module 5): `configs/conversations.yaml` + `src/pipeline/evaluate_conversations.py` (`--understanding rules` = the previous design, `--conversations <file>`): plays multi-turn conversations through the real graph, Mistral's answer writing switched off (fallbacks), compares what the bot DID (answer subjects + tool arguments / ask slot / refuse / chat / unclear / help) per turn. Sets: `data/challenge/conversations.jsonl` (42, development: also used to tune the prompt and checks) and `conversations_holdout.jsonl` (20, written before any tuning, run once at the end).
- Still open: which optional modules to build (7, 9); a labelling rule for flight_price vs flight_search; improvements listed in `docs/open_issues.md` (to revisit at the end).

## Current status: rebuild for English + French done (2026-12-03 → 12-04; each step approved by the user before it started)

1. ✅ **Data:** `LANGS = ["en", "fr"]`; lexicons, templates, GPT file, generated files, challenge sets (40 lines each) and `gpt_prompt.md` cleaned; re-running the generators reproduces the files exactly; clean re-split (numbers above), leakage 0.
2. ✅ **Language detection = lid.176** (`models/lang_detect/lid.176.ftz`, 938 KB, gitignored; URL in `evaluate.py`). Sets: train + val, challenge (40), `data/challenge/lang_short_messages.jsonl` (40 greetings / one-word replies, user-approved). Reading B: train+val 99.8%, challenge 95%, short messages 95%. Metrics: `eval/metrics/lang_detect_lid176.json`. Bot code and tests cleaned; Supervisor bug fixed (`FILLER_WORDS`: "non, après-demain" corrects the date).
3. ✅ **Classifier retrained with the script:** val accuracy 91.5%, macro F1 91.6%, category accuracy 95.9% (en 89.5 / fr 93.4), train 100%. Metrics: `eval/metrics/classifier_mlp_tfidf.json`.
4. ✅ **NER retrained with the script** (Colab T4, run `2026-12-03_185809`, epoch 4 of 5): train F1 100.0%, **val 99.2%** (LOC 99.6, DATE 97.5; en 98.6 / fr 99.8), **challenge 92.4%** (LOC 94.5, DATE 88.9); identical when re-checked locally. Side-by-side places fixed by the `split_two_places()` rule (val places right in 325/325 messages). Metrics: `eval/metrics/ner_xlmr.json`. `accelerate==1.16.0` pinned.
   Then a **full cleanup** of the removed language: travel filter prompts + few-shot examples (8 replaced by en/fr train messages, approved by the user), rejection word lists in `entity_matcher.py` (generators re-run: identical output), docs, comments, this file, `PROJECT_PLAN.md`. Side effect: the new English currency example fixed the known filter failure ("how much is 200 euros in dinars?" now passes; its strict xfail test became a normal test).
5. ✅ **Travel filter evaluated with the script** (v2 removed from the code; the prompts sent to Mistral are unchanged). **v3 on val: accuracy 96.5%, F1 non-travel 89.5% (precision 81.9, recall 98.6), false rejection rate 3.9% (15 of 387), 1 non-travel let through, 0 unclear; en 96.9 / fr 96.1; challenge 40/40; 1.53 s per message.** v1 baseline: accuracy 78.7%, F1 55.3%, false rejections 22.7%, 15 unclear, challenge 30/40, 0.82 s. Remaining refusals: payment, food, buying currency, cost of living (open issue 2). **User's decision: keep v3 unchanged, no currency rule** (the refused currency questions have no amount; tuning on val mistakes would make val optimistic). Metrics: `eval/metrics/travel_filter_llm.json`. Notebook 02, `eval/predictions/` and the old filter metrics deleted.
6. ✅ **Quick-testing notebook + docs:** `notebooks/quick_test.ipynb` (§1–7: lid.176, filter, NER + rules, classifier, mock tools, two conversations through `handle_query`, a free cell), executed headless and committed with its outputs. `docs/agentic_architecture.md` rewritten to match the code (lid.176, Clarifier without `interrupt`, Clarifier / Chat agent → END, experts as plain nodes, no Supervisor LLM: classifier < 60% → Chat agent, language check flagged only, measured times) + the graph drawn from the code (24 edges, checked against `get_graph(xray=1)`); a note in `langgraph_guide.md` on how our build differs from its Level 10 sketch.
   The 4 problems seen in that notebook run are fixed by step 7 (FIXED off-topic refusal; one answer per result; `resolve_range_start` for "du 20 au 23"; dates written in words by code + weekday check).
7. ✅ **Workflow v3** (2026-12-04, user's request "the most powerful workflow"; see Architecture): Conversation Understanding call + Supervisor checks + Refiner + two requests (`Send`) + dates by code. **Conversations (Mistral's writing off): development 97.5% of messages / 95.2% of conversations (previous design 66.2 / 42.9); held-out 100% (33/33 messages, 20/20 conversations); v3 with the call switched off: dev 67.5 / 42.9, held-out 54.5 / 45.0.** The Supervisor overruled Mistral on 9 of 80 dev messages, all correctly. Module 2 as v4 on val: accuracy 97.8%, F1 non-travel 93.1%, 8 travel refused (v3: 15), 2 let through, challenge 40/40; in the bot (+ classifier ≥ 0.95 guard) ≈ 1 refused / 4 let through. Speeds were measured while another program held the GPU (Mistral ~94% on CPU): re-measure with the GPU free. Metrics: `eval/metrics/conversations.json`, `eval/metrics/travel_filter_llm.json` (v4 block). Doc: `docs/workflow_explained.md`.

Tests now: 292 + 9 slow pass.

**Next (nothing started; the user chooses):** re-measure speed with the GPU free; final evaluation on the test set; double-annotation sample (~100 rows) with an agreement rate; optional modules 7 / 9; human evaluation (30 queries, ≥ 3.5/5); flight_price vs flight_search labelling rule; open issues 2, 3, 4, 6, 7, 8 in `docs/open_issues.md`.

## Conventions

- Run scripts as modules from the repo root with the venv's Python: `C:\Users\medbe\venvs\travel-chatbot\Scripts\python.exe -m src.data_gen.fill_templates`. Imports are `from src.labels import ...`.
- Put temporary check scripts in the session scratchpad, not in the repo.
- **Training happens in scripts, not notebooks** (see hard rule 4). The user still wants training and metrics explained slowly, assuming no prior knowledge, and the run reports must give the same visibility the notebooks gave (progress printed live, figures, tables, error examples).
