# Multilingual Travel Agency Chatbot (English / French)

An agentic chatbot for a travel agency that sells trips to and from Tunisia. The user writes in **English or
French** and the bot answers **in the same language** about flights, hotels, local transport, the destination
(weather, activities, visas) and money (currency exchange, trip cost, payment).

Everything runs **locally on a laptop**:
- four AI models read each message;
- a **LangGraph** multi-agent workflow decides what to do and remembers the conversation;
- facts come only from our own travel data;
- a local LLM (**Mistral 7B** through Ollama) writes the answer, and code checks it.

There is no paid AI service and no external travel API.

Academic project (AI engineering degree).

```
User:  I'm looking for a hotel in hammamet
Bot:   For which date?
User:  this friday
Bot:   For Friday, December 11 in Hammamet, here are the hotels:
       - Dar Nour (3 stars), 145 TND per night with breakfast, rating 6.3
       - Yasmine Beach Resort (3 stars), 165 TND per night with breakfast, rating 7.0 ...
User:  one with a pool?
Bot:   In Hammamet, there are hotels with a pool: Yasmine Beach Resort ..., Corail Palace ...
```

---

## Results at a glance

| Part | Measure | Result |
|---|---|---|
| Whole chatbot | messages handled correctly in multi-turn conversations | **97.5 %** on development and **100 %** on held-out conversations (previous design: 66.2 %) |
| Language detection (lid.176) | accuracy, 2,563 messages | **99.8 %** |
| Travel filter (Mistral, prompted) | accuracy / F1 on "not travel" | **97.8 %** / **93.1 %** |
| Subcategory classifier (MLP on TF-IDF) | accuracy / macro F1, 15 classes | **91.5 %** / **91.6 %** |
| NER (fine-tuned XLM-RoBERTa) | entity F1 on val / on places and dates never seen | **99.2 %** / **92.4 %** |

The models are measured on the validation and challenge sets. The test set (450 messages) is kept untouched for
the final evaluation.

---

## Architecture: the agents

The chatbot is a **LangGraph** graph: each step is a node, and the nodes share one state. One saved state per
conversation (`thread_id`) is the bot's memory. Every message goes through 4 stages.

```mermaid
flowchart TD
    M([User message]) --> U
    subgraph U ["① UNDERSTANDING (subgraph, parallel readers)"]
        L["Language<br/>lid.176"]
        E["Places, dates, amounts<br/>XLM-R NER + rules"]
        C["Subject guess<br/>MLP classifier"]
        I["Conversation Understanding<br/>Mistral reads the conversation"]
        E --> C
        E --> I
    end
    U --> S{"② SUPERVISOR<br/>checks Mistral's reading<br/>against the evidence,<br/>decides the route"}
    S -->|"information missing"| Q["Clarifier<br/>asks one question"]
    S -->|"small talk / off-topic / unclear"| CH["Chat agent"]
    S -->|"'anything cheaper?'"| R["Refiner<br/>re-sorts the last results"]
    S -->|"one or two requests (Send)"| X["5 travel experts<br/>call the data tools<br/>in parallel if two"]
    R --> W["④ RESPONDER<br/>Mistral writes from the data,<br/>code checks every number"]
    X --> W
    Q --> END([Reply])
    CH --> END
    W --> END
```

### ① Understanding: four readers

A subgraph that runs in two parallel rounds:
- **round 1:** language ∥ entities;
- **round 2:** classifier ∥ interpreter (both need the entities).

| Reader | What it gives |
|---|---|
| **Language** (lid.176) | `en` or `fr` + a confidence. The first message sets the conversation language; afterwards only a confident detection (≥ 0.80) changes it |
| **Entities** (XLM-R NER + rules) | canonical places (jerba → Djerba), their role (origin / destination), real dates ("après-demain" → 2026-11-27), amounts, currencies, people, nights, airlines |
| **Classifier** (MLP) | the best subject among 15, its confidence and the top 2 |
| **Interpreter** (Mistral) | what the user is **doing**, read with the memory and the bot's last message. Forced JSON `{"kind", "subject"}`, one of 9 kinds: new_request, answer, follow_up, correction, refine, two_requests, small_talk, off_topic, unclear |

### ② The Supervisor: the decision-maker (plain code)

The Supervisor **follows Mistral's reading unless the evidence or the memory disagree**, and explains every
decision in one line (`route_reason`). Its main checks:
- the answer to a pending question is an answer;
- if Mistral says "off-topic" but the classifier is ≥ 95 % sure it is travel, it is travel;
- "refine" needs results in memory and no new place or date;
- a follow-up changes subject only if the classifier agrees;
- a new request's subject is Mistral's if it is in the classifier's top 2, else the classifier's if ≥ 60 % sure.

If the Mistral call fails, it falls back to deterministic rules, and the bot keeps working.

It then routes the message:
- to the **Chat agent**;
- to the **Refiner**;
- to the **Clarifier**, when a place is doubtful or required information is missing (at most 2 questions);
- or to **one or two experts**, started in parallel with LangGraph's `Send`.

### ③ The workers

| Agent | Role |
|---|---|
| **5 travel experts** (Flights, Hotels, Destination, Money, Local transport) | fill in explicit defaults (from Tunis, 1 night...), call the subject's data tool, store the result |
| **Refiner** | re-sorts or filters the results kept in memory (cheaper, best rated, stars, pool / spa..., earlier, later, direct, airline). No new search, no LLM |
| **Clarifier** | asks one fixed question in the user's language ("Pour quelle date ?") |
| **Chat agent** | Mistral for small talk and unclear messages; a **fixed** refusal for off-topic messages; a fixed help message after 2 misunderstood messages |

### ④ The Responder

1. **Writes the dates in words by code** ("vendredi 27 novembre"), because a 7B model gets weekdays wrong.
2. **Asks Mistral** to write the answer **from the data only**, streamed word by word.
3. **Checks the answer.** Every number must exist in the data or the user's messages, and every weekday must match
   the dates. If a check fails, the answer is replaced by a **data card** showing the data itself.

### Who decides what

| | Trusted with | Never trusted with |
|---|---|---|
| **Our models** | language, exact places and dates, amounts, subject guess | the conversation (they read one message alone) |
| **Mistral 7B** | what a message means in the conversation; natural sentences | facts, numbers, dates, the reply language, the final decision |
| **Plain code** | decisions, defaults, filtering, checks | understanding free text |

Facts come **only** from the data tools (`src/mock_api/service.py`: 11 API-shaped functions over generated, realistic
data: 43 cities' climate, 176 hotels, a weekly flight timetable, exchange rates, visa rules for a Tunisian
passport).

### Memory

The memory is kept per conversation by LangGraph's checkpointer, in RAM. It holds:
- the conversation language;
- the current subject;
- the known information (place, dates, people, nights);
- the question the bot is waiting for;
- the **full last results** (used by the Refiner);
- the number of messages misunderstood in a row;
- the history.

A new value replaces the old one, so "no, the day after" only changes the date. The results of two parallel
experts are merged by a reducer.

---

## The models

### 1. Language detection: fastText lid.176 (pretrained, evaluated)

- **How it works:**
  1. The text is cut into words and character n-grams ("voy", "oya").
  2. Each piece has a learned vector; the vectors are averaged.
  3. One linear layer and softmax give probabilities over 176 languages.

  We compare only P(en) and P(fr).
- **Training:** none by us; it was trained by Facebook on labelled multilingual text.
- **Evaluation:** 99.8 % on 2,563 of our messages; 95 % on hard and very short messages. Above 0.80 confidence it is
  right 100 % of the time, which sets the bot's language-switch threshold.

### 2. Travel filter and Conversation Understanding: Mistral 7B Instruct (prompted, evaluated)

- **How it works:** a decoder transformer (32 layers, about 7 billion weights), run locally by Ollama in 4-bit form.
  It is used with a prompt containing:
  - definitions of the 15 subjects and the 9 kinds;
  - 11 hand-written solved examples (few-shot), none taken from any evaluation set;
  - the memory, the bot's last message and what NER found.

  Temperature 0 and a JSON schema force a fixed answer format.
- **Training:** none by us (the "learning" is in the prompt). It replaces the brief's One-Class SVM: "not travel"
  is unlimited, and the LLM reads meaning, not words.
- **Evaluation:** each message is judged alone, and small_talk / off_topic count as "not travel".

  | Prompt version | Accuracy | F1 on "not travel" | Travel messages refused |
  |---|---|---|---|
  | v1, zero-shot baseline | 78.7 % | 55.3 % | 88 |
  | v3, old filter | 96.5 % | 89.5 % | 15 |
  | **v4, Conversation Understanding (used)** | **97.8 %** | **93.1 %** | **8** |

  Challenge set: 40/40.

### 3. Subcategory classifier: MLP on TF-IDF (trained from scratch)

- **How it works:**
  1. Places and dates are masked (`<LOC>`, `<DATE>`), so the model learns intent, not city names.
  2. TF-IDF on words + character 2–5-grams gives 9,707 features.
  3. An MLP with one hidden layer of 64 ReLU neurons and softmax picks among 15 subcategories (about 622,000
     weights).
- **Training:**
  - TF-IDF is fitted on train only;
  - Adam (learning rate 0.001, batches of 32), L2 alpha 0.001, seed 42;
  - early stopping on the val loss kept epoch 37; 57 s on the laptop;
  - a settings grid showed all sizes within 1.6 points.
- **Evaluation (val):** accuracy 91.5 %, macro F1 91.6 %, category accuracy 95.9 % (train 100 %). The main confusion
  is flight_price ↔ flight_search (same expert in the bot).

### 4. NER: XLM-RoBERTa base, fine-tuned (+ rules)

- **How it works:**
  - A multilingual encoder transformer (12 layers, 277 million weights), pretrained by masked language modelling on
    100 languages.
  - We added a 5-label token classification head (BIO: O, B-LOC, I-LOC, B-DATE, I-DATE).
  - The first sub-word of each word carries the word's label.
  - Rules then give the meaning: canonical place, ISO date, origin or destination, amounts.
- **Training:** fine-tuned on Google Colab (T4):
  - all 2,107 train messages;
  - AdamW, learning rate 3e-5 with 10 % warmup, 5 epochs, batches of 16, fp16;
  - the best val-F1 epoch was kept (epoch 4).
- **Evaluation:** entity-level F1 with seqeval (label and both boundaries must be exact):

  | Set | Entity F1 |
  |---|---|
  | train | 100 % |
  | val | **99.2 %** |
  | challenge (places and dates outside our lexicons) | **92.4 %** |

### The dataset

- **3,013 messages** (en 1,499 / fr 1,514):
  - template sentences with exact automatic entity labels;
  - GPT-written messages, labelled by our entity matcher;
  - 461 non-travel messages.
- **Split:** template-aware and stratified 70 / 15 / 15 (train 2,107 / val 456 / test 450), seed 42, with **0
  leakage** between the sets.
- **Hand-written challenge sets** for each model, plus 62 multi-turn conversations to evaluate the whole bot.

---

## How the whole bot is evaluated

`src/pipeline/evaluate_conversations.py` plays multi-turn conversations through the real graph, with memory. For
each message it checks **what the bot did**:
- answered the right subject with the right tool inputs;
- asked for the right information;
- refused;
- chatted;
- or said it did not understand.

| Bot | Development (42 conversations) | Held-out (20, written before tuning) |
|---|---|---|
| Previous design (filter + rules) | 66.2 % | |
| **Current design** | **97.5 %** | **100 %** |
| Current design with Mistral's reading switched off | 67.5 % | 54.5 % |

The project also has **292 automatic tests + 9 end-to-end tests** with the real Mistral (`pytest`, `pytest -m slow`).

---

## Run it

Requirements: Python 3.11, [Ollama](https://ollama.com) with `mistral:7b-instruct`, and the trained models in
`models/`. The models are not in git: the NER model is trained with `notebooks/04_ner_colab_launcher.ipynb`, the
classifier with `python -m src.classifier.train`, and lid.176 is downloaded from
[fastText](https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz) into `models/lang_detect/`.

```
pip install -r requirements.txt
python -m uvicorn src.app.api:app --port 8000     # the bot behind a streamed API (FastAPI)
python -m streamlit run src/app/ui.py             # the chat page → http://localhost:8501
```

The chat page shows, for every answer, the steps of the graph live, the route and its reason, what each model
found, the tool called and the checks.

---

## Repository layout

```
src/
  lang_detect/      Module 1: lid.176 (detect.py, evaluate.py)
  travel_filter/    Module 2: Mistral filter prompts + evaluation
  classifier/       Module 3: MLP on TF-IDF (train.py, classify.py)
  ner/              Module 4: XLM-R NER (train.py, extract.py) + rules.py
  pipeline/         Module 5: the LangGraph graph and its agents
  mock_api/         the travel data tools and the data generator
  app/              Module 6: FastAPI + Streamlit + feedback (SQLite)
configs/            one YAML per training / evaluation script
data/               lexicons, templates, generated + processed dataset, challenge sets, mock travel data
eval/metrics/       final metrics of every model and of the whole bot
reports/            one report per model + the workflow, dataset, data tools, app and tests
docs/               the workflow explained in detail, LangGraph guide, open issues
tests/              unit, scenario, training and end-to-end tests
```

## Learn more

- [reports/](reports/README.md): one readable report per model (definition, how it works inside, training,
  evaluation), plus the workflow, the dataset, the data tools, the app and the tests.
- [docs/workflow_explained.md](docs/workflow_explained.md): the full workflow, every check and worked
  conversations.
- [docs/open_issues.md](docs/open_issues.md): known limits.
