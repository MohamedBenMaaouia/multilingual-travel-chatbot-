# Agentic architecture of the travel chatbot (LangGraph)

> Status: **previous version (v2.1)**, replaced on 2026-12-04 by v3, described in
> [`workflow_explained.md`](workflow_explained.md). Kept as the design history for the report: v3 replaced the travel
> filter call by the Conversation Understanding call (Mistral reads the conversation, the Supervisor checks it; the
> rules A / B / C below became its fallback) and added the Refiner and two requests in one message. Measured
> difference: `src/pipeline/evaluate_conversations.py`.
> LangGraph concepts used here are explained in [`langgraph_guide.md`](langgraph_guide.md).
> Diagrams are in Mermaid: they render on GitHub, or in VS Code with the "Markdown Preview Mermaid Support" extension.

---

## 1. The big picture: one message goes through 4 stages

```
                              ┌───────────────────────────────┐
                              │      CONVERSATION MEMORY      │   (remembers the conversation
                              │  language, topic, slots, ...  │    between messages)
                              └───────────────┬───────────────┘
                                              │ read / write
 user ──►  ① UNDERSTAND  ──►  ② DECIDE  ──►  ③ ACT  ──►  ④ ANSWER  ──►  user
           "what did the      "what should   "do the     "say it in the
            user say?"         I do?"          work"      user's language"
```

| Stage | Agent | One-sentence job |
|---|---|---|
| ① UNDERSTAND | **Understanding agent** | Turns the raw message into a clear "message card" (language, intent, places, dates...) |
| ② DECIDE | **Supervisor** | Reads the card + the memory and picks **one** route, with plain rules |
| ③ ACT | **5 travel experts**, or the **Clarifier**, or the **Chat agent** | Does the work for that route |
| ④ ANSWER | **Responder** | Turns an expert's data into the reply in the user's language, checks it, never fails |

```mermaid
flowchart LR
    U([user message]) --> A[① Understanding agent]
    A --> S{② Supervisor}
    S -->|travel question, info complete| E[③ Travel experts]
    S -->|info missing or doubtful| C[③ Clarifier]
    S -->|greeting, thanks, off-topic, unclear| H[③ Chat agent]
    E --> R[④ Responder]
    R --> O([reply])
    C -->|fixed question| O
    H -->|Mistral's reply| O

    classDef understand fill:#dbeafe,stroke:#2563eb,color:#111
    classDef decide fill:#fef3c7,stroke:#d97706,color:#111
    classDef act fill:#dcfce7,stroke:#16a34a,color:#111
    classDef answer fill:#fce7f3,stroke:#db2777,color:#111
    class A understand
    class S decide
    class E,C,H act
    class R answer
```

Only the experts go through the Responder: the Clarifier and the Chat agent write their reply themselves
(a fixed question, or Mistral's small talk), so the turn ends right after them.

That's the whole system: **6 kinds of agent, 4 stages, 3 routes.**

---

## 2. The real graph, drawn from the code

Produced by `build_graph().get_graph(xray=1).draw_mermaid()` (`src/pipeline/graph.py`; `xray=1` also shows the
nodes inside the Understanding agent). Only the node names were tidied for readability (LangGraph writes
`understanding:language` as `understanding\3alanguage`). Dotted arrows = the Supervisor's choice (one of them
per message); plain arrows = always followed. The same structure is served by the API at `GET /graph`.

```mermaid
graph TD;
	start([START]) --> u_start;
	subgraph understanding
	u_start(( )) --> language;
	u_start --> entities;
	u_start --> travel_filter;
	entities --> classifier;
	language --> u_end(( ));
	classifier --> u_end;
	travel_filter --> u_end;
	end
	u_end --> supervisor;
	supervisor -.-> clarifier;
	supervisor -.-> chat;
	supervisor -.-> flights;
	supervisor -.-> hotels;
	supervisor -.-> destination;
	supervisor -.-> money;
	supervisor -.-> local_transport;
	flights --> responder;
	hotels --> responder;
	destination --> responder;
	money --> responder;
	local_transport --> responder;
	clarifier --> finish([END]);
	chat --> finish;
	responder --> finish;
```

---

## 3. Stage ① — the Understanding agent

**Job:** read the message once, with all our models, and produce a **message card**.
It is a small graph of its own (a *subgraph*) used as one node of the main graph (`understanding.py`).

```mermaid
flowchart LR
    M([message]) --> L[Language<br/>lid.176]
    M --> N[Places & dates<br/>XLM-R NER + rules]
    M --> I[Travel filter<br/>Mistral, JSON]
    N --> K[Subcategory<br/>MLP classifier]
    L --> CARD[(message card)]
    K --> CARD
    I --> CARD

    classDef model fill:#dbeafe,stroke:#2563eb,color:#111
    class L,N,I,K model
```

The three branches run **at the same time** (in parallel), so the slow one (Mistral, ~1.5–2.5 s) hides the fast ones
(~50 ms). The classifier waits for the NER, because it reads the message with places and dates replaced by
`<LOC>` / `<DATE>` (like its training data, `text_masked`).

| Part | Uses (Module) | Gives |
|---|---|---|
| Language | `detect_language()`: lid.176, P(en) vs P(fr) (Module 1) | `en` / `fr` + confidence |
| Places & dates | `extract_entities()` + `extract_slots()` (Module 4) | Djerba (destination), 2026-11-27, 2 people, 300 TND... |
| Subcategory | `classify()` on the masked message (Module 3) | `flight_price` + confidence + 2nd choice |
| Travel filter | `classify_travel()`, prompt v3 (Module 2; val accuracy 96.5%, 3.9% of travel questions refused) | travel or other |

The filter looks at the message **alone**. Short messages that continue the conversation ("tomorrow", "and in Sousse?")
are recognised by the Supervisor with the memory (section 4), not by the filter. If Ollama fails, the filter
answers "unknown", which counts as travel.

**The message card (example, today = Wednesday 2026-11-25):**
```
text:        "how much is the flight from tunis to jerba on friday?"
language:    en (99%)
travel:      yes
subcategory: flight_price (96%)
places:      Tunis (origin), Djerba (destination)
dates:       2026-11-27
```

---

## 4. Stage ② — the Supervisor (the orchestrator)

**Job:** look at the card and the memory, and choose **one route** (`supervisor.py`). It uses **plain rules only,
memory first**: no model and no LLM, so each decision is instant and explained in one line (`route_reason`, shown
in the app's debug view). It is the only agent that writes the memory.

```mermaid
flowchart TD
    CARD[(message card<br/>+ memory)] --> A{A: the bot asked a question<br/>and the message answers it?}
    A -->|yes| FILL[fill the slot,<br/>keep the topic]
    A -->|no| B{B: topic in memory, new values,<br/>no clear new subject?}
    B -->|yes| FILL2[follow-up or correction:<br/>new values replace old ones,<br/>keep the topic]
    B -->|no| Q1{C: travel filter says OTHER,<br/>or classifier below 60%?}
    Q1 -->|yes| CHAT[Chat agent]
    Q1 -->|no| NEWQ[new question:<br/>topic = subcategory]
    FILL --> Q2
    FILL2 --> Q2
    NEWQ --> Q2{doubtful place,<br/>or required info missing?}
    Q2 -->|yes| CLAR[Clarifier]
    Q2 -->|no| EXP[Travel expert<br/>for this topic]

    classDef decide fill:#fef3c7,stroke:#d97706,color:#111
    class A,B,Q1,Q2,FILL,FILL2,NEWQ decide
```

The two **memory rules** come first, because short messages that continue the conversation make no sense alone
(the travel filter could even call them "other"; see `open_issues.md` #1):
- **A, answer to our question:** the bot asked "for which date?", the user says "tomorrow" → fill the date and continue;
- **B, follow-up:** "and in Sousse?" → same topic as before, only the city changes;
- **B, correction:** "no, the day after tomorrow" → the new date replaces the old one, redo.
  A follow-up and a correction are the same operation: **new values overwrite the old slots**.

"Clear new subject" means the classifier is at least 60% sure of a *different* subcategory **and** the message has a
real word besides places, dates and small words like "no", "and", "non", "et". Without that last condition,
a message that is only a date ("<DATE>") would look like a weather question at 99%.

Other rules:
- **Unclear message:** if the classifier is below 60% sure, the Supervisor does not invent a topic; the Chat agent
  asks the user what they need. (An LLM decision for these cases was planned but not built: the simple rule was
  enough in the scenario tests and costs no extra Mistral call.)
- **Conversation language:** the first message sets it (even when unsure); after that, only a confident
  detection (c ≥ 0.80) changes it, so "paris ?" or "demain" keep the conversation's language.
- **Required information** per subcategory (e.g. `hotel_price` needs a city and a date, `flight_price` only a
  destination); everything else has a default in the experts.

---

## 5. Stage ③ — the agents that do the work

### 5a. The 5 Travel experts (one per category)

Each expert is **one node** (`experts.py`), a plain Python function of about a millisecond (no LLM). The Supervisor
already checked the required information, so an expert only does 4 steps:

```mermaid
flowchart LR
    IN([topic + slots<br/>from memory]) --> D[1. fill defaults<br/>origin Tunis, 1 night...]
    D --> T[2. pick the tool<br/>for the subcategory]
    T --> M[3. map slot names<br/>to the tool's arguments]
    M --> C[4. call the tool<br/>mock API]
    C --> OUT([result → Responder])

    classDef act fill:#dcfce7,stroke:#16a34a,color:#111
    class D,T,M,C act
```

| Expert | Handles (subcategories) | Required info | Tools (`src/mock_api/service.py`) |
|---|---|---|---|
| ✈️ **Flights** | flight_search, flight_price, baggage | destination (baggage: airline) | `search_flights()`, `get_baggage_rules()` |
| 🏨 **Hotels** | hotel_search, hotel_price, hotel_facilities | city + date (facilities: city) | `search_hotels()` |
| 🌍 **Destination** | weather, activities, visa_documents | city (visa: country or city) | `get_weather()`, `get_activities()`, `get_visa_info()` |
| 💰 **Money** | exchange_rate, trip_cost, payment_methods | currency / place | `get_exchange_rate()`, trip-cost estimate (flights + hotels), `get_payment_info()` |
| 🚕 **Local transport** | car_rental, transfer_taxi, public_transport | place / city | `get_car_rental()`, `get_airport_transfer()`, `get_public_transport()` |

The tools read the generated files in `data/mock_api/` (weather, hotels, flights, exchange rates, `country_info.json`,
`city_info.json`). Every tool answer has `found` + a short `reason`: "not found" is a normal result that the
Responder explains. The expert writes `result` = {topic, tool, arguments, **defaults used**, data}.

Defaults: origin Tunis; no flight date → the weekly timetable; hotel 1 night; weather date = today; currency
target TND (EUR when changing from TND); trip cost = return flight × people + cheapest hotel × rooms
(1 room per 2 people), 7 nights, in 30 days.

### 5b. The Clarifier

**Job:** ask **one** short, fixed question for what is missing or doubtful, in the conversation's language
(`clarifier.py`, no LLM, instant). The Supervisor already decided *what* to ask and wrote it in `pending`.

- missing: "Pour quelle date ?" / "Where would you like to go?"
- doubtful place (fuzzy score 0.80–0.85, e.g. "sousee"): "I didn't understand which place you mean. Could you write its name again?"
- asks **at most 2 times** for the same thing; after that, the expert answers with what it has (defaults).

**No LangGraph `interrupt` (deliberate).** The Clarifier replies and the turn ends. The user's answer arrives as a
normal new message, goes through the Understanding agent ("tomorrow" → 2026-11-26), and the Supervisor's rule A
puts it in the waiting slot. With `interrupt`, the answer would skip the Understanding agent.

### 5c. The Chat agent

**Job:** everything that is not a travel request we can answer: greetings, thanks, off-topic questions and
unclear messages (`chat_agent.py`). **Mistral writes a short reply** (streamed) in the conversation's language,
guided by 6 solved examples (a greeting/thanks, an off-topic question and an unclear message, in English and French):
- greeting / thanks → friendly reply + "how can I help with your trip?"
- off-topic → a **fixed** polite refusal, no LLM (Mistral used to refuse and then answer anyway, e.g. a whole
  recipe). Off-topic = the filter said OTHER and the message is not short small talk (`is_small_talk()`)
- unclear → asks what they need for their trip

The language is given to Mistral by the Supervisor; Mistral never chooses it. If Mistral fails (Ollama down,
an error, stuck for 60 s): **one neutral template** per language ("I'm your travel assistant. How can I help
with your trip?").

---

## 6. Stage ④ — the Responder

**Job:** turn the expert's structured result into a short, natural reply, **and never fail** (`responder.py`).

```mermaid
flowchart LR
    RES([expert result]) --> P[keep what answers<br/>the question]
    P --> W[write the reply<br/>Mistral, streamed]
    W --> CHK{every number<br/>in the reply is<br/>in the data?}
    CHK -->|yes| OUT([reply])
    CHK -->|no| T[data card<br/>key facts as short lines]
    W -.->|Mistral fails| T
    T --> OUT

    classDef answer fill:#fce7f3,stroke:#db2777,color:#111
    class P,W,CHK,T answer
```

- **Prompt:** instructions + 6 solved examples (3 en / 3 fr: found, not found, a follow-up, a correction) + the
  **latest** message + REQUEST (subject + the expert's arguments) + the defaults used + the data as JSON. Older
  messages are not shown: Mistral used to answer the previous question too. Mistral must use only the facts in the data and say what it assumed
  ("departing from Tunis").
- **Streamed:** the words appear while Mistral writes, the first ones after ~3–5 s. A short answer takes ~10–20 s
  in total, a list of hotels or flights 25–45 s (measured warm, it varies with the GPU's state; see `open_issues.md` #3).
- **Numbers check:** every number in the reply must exist in the data, the arguments, the defaults or the user's
  messages (0–10 and list sizes are allowed). Otherwise the reply is **replaced** by the data card.
- **Language check:** lid.176 reads the reply; a mismatch is only **flagged** in `reply_checks` (debug view),
  not replaced (user's choice; the language is already imposed by the prompt).
- **Fallback:** the data card, built from the data without any LLM, in English and French. The user always gets
  an answer.

---

## 7. Memory: what the bot remembers

Kept by LangGraph's **checkpointer** (`InMemorySaver`, RAM only), one conversation per `thread_id`
(`state.py`). Only the Supervisor writes the first four items.

| Memory item | Example | Used for |
|---|---|---|
| conversation language | `fr` | messages without a clear language, like "paris ?" |
| current topic | `flight_price` | follow-ups ("and in Sousse?") |
| collected info (slots) | destination = Djerba, date = 2026-11-27 | filling the gaps across messages |
| pending question | waiting for: date (asked 1 time) | understanding the user's next answer (rule A) |
| last result | the flights found | kept for later ("anything cheaper?"); not used by any agent yet |
| message history | all messages | the Responder's prompt and numbers check (last 3 user messages) |

Everything else in the state (the message card, route, result, reply, timings) is reset at each new message.

---

## 8. Four examples, step by step (today = Wednesday 2026-11-25)

**A. A clear question:** "how much is the flight from tunis to jerba on friday?"
1. ① card: en · travel · flight_price · Tunis → Djerba · 2026-11-27
2. ② rule C, new question, everything present → **Flights expert**
3. ③ `search_flights(Tunis, Djerba, 2026-11-27)` → the flights of that day
4. ④ Mistral: "On Friday 27 November there are ... flights from Tunis to Djerba, from ... TND."

**B. Missing information:** "je cherche un hôtel à paris"
1. ① card: fr · hotel_search · place Paris · **no date**
2. ② required date missing → **Clarifier** → "Pour quelle date ?" (the turn ends)
3. user: "demain" → ① card: date 2026-11-26 (no topic of its own)
4. ② rule A: the bot was waiting for a date and got one → memory has Paris + date → **Hotels expert** → ④ reply

**C. A follow-up:** after a weather answer for Djerba, the user writes "and in Sousse?"
1. ① card: place Sousse · no clear new subject ("and" is a small word)
2. ② rule B: topic = weather, new place → Sousse replaces Djerba → **Destination expert** → ④ reply

**D. Off-topic:** "give me a couscous recipe"
1. ① card: travel filter says OTHER · no topic in memory to continue
2. ② rule C → **Chat agent** → Mistral: "Sorry, I can only help with travel ..."

These and more are tested in `tests/test_scenarios.py` (with a fake LLM) and `tests/test_end_to_end.py` (real Mistral).

---

## 9. What is left out on purpose (possible later extensions)

To keep the design clear and fast on our hardware, these are **not** built:
- several questions in one message handled in parallel (today the bot answers the subcategory the classifier
  picks; optional Module 7 would split the message);
- a long-term user profile across conversations;
- an LLM that freely chains tools (ReAct agent) for open-ended trip planning;
- a second LLM as a "judge" of the reply;
- an LLM decision in the Supervisor for unclear messages (they go to the Chat agent, see section 4).

Each could be added later as one extra node without changing the 4 stages.

---

## 10. LLM calls per message (the real cost on our GPU)

Mistral writes ~8.6 tokens/s on the RTX 2050; the travel filter takes ~1.5–2.5 s and runs in parallel with the other models.
The first message after a start is slower (~15 s more): the models are loaded, which is why the app calls `warm_up()`.

| Case | Mistral calls | What the user waits for |
|---|---|---|
| Clear travel question | 2 (travel filter + Responder, streamed) | first words after ~3–5 s, then the rest streams |
| Clarification question | 1 (travel filter only) | ~2–2.5 s, fixed question |
| Greeting / thanks / off-topic / unclear | 2 (travel filter + Chat agent, streamed) | first words after ~3 s |
| Mistral down | 0 effective | filter "unknown" (= travel); data card or template reply |

---

## 11. Build order (all done)

1. ✅ Travel data tools (`src/mock_api/service.py`) + info files.
2. ✅ The state + memory (`src/pipeline/state.py`), and the **Understanding agent** (`understanding.py`; travel filter prompt v3).
3. ✅ The **Supervisor** (`supervisor.py`), the **Chat agent** (`chat_agent.py`: Mistral, streamed, one fallback) and the **Clarifier** (`clarifier.py`: fixed questions, no `interrupt`).
4. ✅ The **5 Travel experts** (`experts.py`: one node each, sharing the same 4 steps; plain functions, not sub-graphs, since each is ~1 ms of Python) + the main graph (`graph.py`).
5. ✅ The **Responder** (`responder.py`: streamed; numbers check → replace by a data card; language check flagged only).
6. ✅ Follow-ups and corrections (Supervisor rules A and B, small words like "non" / "and"). The planned LLM decision for unclear cases was replaced by a rule (classifier below 60% → Chat agent).
7. ✅ Scenario and end-to-end tests (`tests/test_scenarios.py`, `tests/test_end_to_end.py`) + the graph drawn from the code (section 2).
8. ✅ Entry point `src/pipeline/chatbot.py` (`warm_up`, `stream_query`, `handle_query`) + the app (FastAPI + Streamlit, Module 6).
