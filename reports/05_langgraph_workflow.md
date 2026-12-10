# Report 5 — The LangGraph workflow (how the chatbot thinks)

**Module 5 of the project.** The four models of Reports 1–4 each do one small job. This report explains how they
are put together into one chatbot that holds a conversation: who reads the message, who decides, where the facts
come from, what the bot remembers, and what happens when something goes wrong.

A longer version, with every check and more examples, is in `docs/workflow_explained.md`.

| | |
|---|---|
| Orchestrator | **LangGraph** (a library to build an application as a **graph** of steps sharing one state) |
| Design | **agentic**: specialist agents, a supervisor, memory per conversation |
| Version | v3 (2026-12-04) |
| Main result | **97.5 %** of messages handled correctly on 42 development conversations, **100 %** on 20 held-out conversations (previous design: 66.2 %) |

---

## 1. LangGraph in five ideas

| Idea | What it is | In our bot |
|---|---|---|
| **State** | one shared "notebook" that every step reads and writes | the message, what was found, the decision, the results, the reply |
| **Node** | one step: a function that reads the state and returns what it adds | each reader, the Supervisor, each expert, the Responder |
| **Edge** | an arrow: "after this node, run that one". **Conditional edges** choose the next node from the state | the Supervisor's decision chooses the next node |
| **Parallel branches and `Send`** | nodes that are ready at the same time run together; `Send` starts the same or different nodes several times, each with its own input | the readers run in parallel; two requests start two experts in parallel |
| **Checkpointer** | saves the state after each message, one saved state per conversation (`thread_id`) | the bot's **memory** |

Why a graph and not one long function: each step is separate, testable and visible (the chat page shows the path
of every message through the graph), and the parallelism and the memory come from LangGraph for free.

---

## 2. The big picture: 4 stages

```mermaid
flowchart TD
    M([User message]) --> U
    subgraph U ["① UNDERSTANDING (a subgraph)"]
        L["Language<br/>lid.176"]
        E["Places, dates, amounts<br/>XLM-R NER + rules"]
        C["Subject guess<br/>MLP classifier"]
        I["What is the user doing?<br/>Mistral reads the conversation"]
        E --> C
        E --> I
    end
    U --> S{"② SUPERVISOR<br/>checks Mistral's reading,<br/>decides the route"}
    S -->|"information missing"| Q["Clarifier: one question"]
    S -->|"small talk / off-topic / unclear"| CH["Chat agent"]
    S -->|"'anything cheaper?'"| R["Refiner"]
    S -->|"one or two requests"| X["Travel experts (5)<br/>in parallel if two"]
    R --> W["④ RESPONDER<br/>Mistral writes, code checks"]
    X --> W
    Q --> END([Reply])
    CH --> END
    W --> END
```

1. **Understanding**: four readers. Three read the message alone (language, places/dates/amounts, subject); the
   fourth, Mistral, reads it **with the conversation** and says what the user is doing.
2. **Supervisor** (plain code): checks Mistral's reading against the evidence and the memory, then decides the
   route. Every decision is explained in one line.
3. **Workers**: 5 travel **experts** fetch the data; the **Refiner** filters results already found; the
   **Clarifier** asks for missing information; the **Chat agent** handles greetings and off-topic messages.
4. **Responder**: Mistral turns the data into a short answer in the user's language; code checks every number
   and weekday.

---

## 3. The key idea: who decides what

| Kind of "brain" | Parts | Trusted with | Never trusted with |
|---|---|---|---|
| **Our measured models** | lid.176, NER + rules, classifier | language, exact places, exact dates, amounts, subject guess | the conversation (they read one message alone) |
| **Mistral 7B** | understanding call, Responder, Chat agent | what a message means in the conversation; natural sentences | facts, numbers, dates, the reply language, the final decision |
| **Plain code** | Supervisor, experts, Refiner, Clarifier, checks | rules that must always hold, explainable, instant | understanding free text |

So: **facts come only from our data files**; **places and dates only from NER + rules**; **what the user is
doing** is read by Mistral and **checked by code**; **every number Mistral writes is verified**.

Why not give everything to Mistral? On this laptop it writes about 9 words per second, and a 7-billion-weight model
is weak at exactly the precise parts: it gets weekdays wrong, can mix two cities, can invent a price.

---

## 4. The memory (state kept between messages)

One memory per conversation, saved by the checkpointer (in RAM: restarting the app forgets everything).

| Item | Example | Used for |
|---|---|---|
| conversation language | `fr` | every reply |
| current subject | `hotel_search` | follow-ups: "and in Sousse?" |
| known information | place = Hammamet, date = 2026-11-27, nights = 3 | not asking twice; corrections |
| the question we are waiting for | "date", asked once | recognising the answer "friday" |
| last results | the 6 hotels found | "anything cheaper?" |
| messages not understood in a row | 1 | the help message after 2 |
| history | every message | Mistral sees the bot's last message |

A new value replaces the old one ("no, the day after" only changes the date). Two lists in the state use a
**reducer** (a rule for combining writes): the results of two experts running in parallel are **added** together
instead of one overwriting the other.

---

## 5. Stage ① Understanding

The Understanding stage is a **subgraph**: a small graph used as one node. It runs in two rounds:

```
round 1:  language (lid.176)          ∥  places, dates, amounts (NER + rules)
round 2:  subject guess (classifier)  ∥  Mistral's reading            ← both need the places and dates
```

**Mistral's reading** (Report 2) is given the memory, the bot's last message, what NER + rules found and the new
message. It answers in a forced format, for example `{"kind": "refine", "subject": "hotel_search"}`, with one of
**9 kinds**:

| Kind | Example |
|---|---|
| new_request | "flights to paris on friday" |
| answer | bot: "For which date?" → "friday" |
| follow_up | "and in Sousse?" |
| correction | "no, the day after tomorrow" |
| refine | "anything cheaper?", "one with a pool?" |
| two_requests | "a flight to Rome and a hotel there" |
| small_talk | "merci, au revoir" |
| off_topic | "give me a recipe from Sfax" |
| unclear | "hmm" |

---

## 6. Stage ② The Supervisor

Plain code, in three steps.

**1. Turn the evidence into values:** "flight from tunis to paris on friday" → origin Tunis, destination Paris,
date 2026-11-27. A lone place in a flight question is the destination.

**2. Decide the kind: follow Mistral unless the evidence or the memory disagree.** The main checks:

| Check | Example |
|---|---|
| The bot asked for a date and the message contains one → it is the answer | waiting for "date" → "demain" |
| Mistral says off-topic, but the classifier is ≥ 95 % sure it is travel → travel request | "what about buses in tunis?" |
| Otherwise off-topic is refused, even if it names a city | "a recipe from Sfax" |
| Small talk or unclear that brings a place or date → a request | "thanks! and in nabeul?" |
| "Refine" needs results in memory and no new place or date | "anything cheaper?" with no results → unclear |
| A follow-up changes subject only if the classifier agrees | "et pour les hôtels là-bas ?" → hotels |
| Subject of a new request: Mistral's if it is in the classifier's top 2; else the classifier's if ≥ 60 % sure | |

On the 80 development messages, the Supervisor overruled Mistral **9 times, always correctly** (most often Mistral
said "refine" for a follow-up that brought a new city).

If Mistral's call fails, the Supervisor uses the **previous rules** (travel filter + three rules A/B/C): the bot
keeps working, just less well.

**3. Act on the kind:**

- small talk / off-topic / unclear → **Chat agent** (after 2 unclear messages in a row: a help message with
  examples);
- refine → **Refiner**;
- a doubtful place ("sousee") → **Clarifier**: "which place did you mean?";
- required information missing (a hotel needs a city and a date, a flight needs a destination...) →
  **Clarifier**, at most twice; then it answers with what it knows;
- otherwise → one expert per request (**1 or 2**), started with `Send`.

---

## 7. Stage ③ The workers

**The 5 travel experts** (Flights, Hotels, Destination, Money, Local transport) are plain code. Each one fills in
**defaults** for what the user did not say (from Tunis, 1 night, today's month...), calls the subject's **data
tool** (Report 7) and stores the result: subject, tool, inputs, defaults, data. Two requests in one message start
**two experts in parallel**; the Responder waits for both.

**The Refiner** re-sorts or filters the **last results** kept in memory, with plain code: cheaper, best rated, more
stars, a facility (pool, spa...), earlier, later, with a checked bag, direct, one airline. No new search and no
LLM, so nothing can be invented.

**The Clarifier** asks **one fixed question** in the conversation's language ("Pour quelle date ?"). The user's
answer comes back as a normal message and goes through Understanding again.

**The Chat agent**: Mistral writes a short friendly reply for small talk or unclear messages. Off-topic messages get
a **fixed** polite refusal (Mistral once refused a recipe and then wrote it anyway).

---

## 8. Stage ④ The Responder

For each result:

1. keep what answers the question (the 5 cheapest hotels, for example);
2. **write the dates in words by code**, in the right language ("vendredi 27 novembre"), because Mistral gets
   weekdays wrong;
3. ask Mistral to write the answer **from the data only**, streamed word by word;
4. **check**: every number in the answer must exist in the data, the inputs or the user's messages; every weekday
   must match the dates. One invented number or wrong weekday → the answer is replaced by a **data card** (the
   data as short lines). Less pleasant, but never wrong.

---

## 9. Worked conversation

An example of how the stages work together, message by message (today = Wednesday 25 November 2026):

| User | Understanding | Supervisor | Reply |
|---|---|---|---|
| "I'm looking for a hotel in hammamet" | Hammamet · classifier hotel_search · Mistral: new_request | a date is required and missing | "For which date?" |
| "this friday" | 2026-11-27 · Mistral: answer | the date we asked for → answer | Hotels expert → "For Friday, November 27 in Hammamet, here are the cheapest hotels… I counted one night." |
| "anything cheaper?" | nothing · Mistral: refine | results in memory + "cheaper" → refine | the 3 cheapest of those hotels |
| "give me a recipe from hammamet" | Hammamet · Mistral: off_topic | refuse; memory untouched | fixed polite refusal |
| "and the weather there?" | Mistral: follow_up weather | new subject, classifier agrees; place kept | the climate of Hammamet in November |

---

## 10. Evaluation

**Method.** Script `src/pipeline/evaluate_conversations.py`. Multi-turn conversations are played through the
**real graph** with memory. For each message we check **what the bot did**: answered the right subject(s) with the
right tool inputs (city, dates, people...), asked for the right information, refused, chatted, or said it did not
understand. Mistral's answer writing is switched off for this test (the data card is used), because we measure
understanding and actions, not wording.

- **Development set**: 42 conversations, 80 messages. Also used to improve the prompt and the checks, so its
  score is **optimistic**.
- **Held-out set**: 20 conversations, 33 messages, written **before** any tuning and run once at the end: the
  **honest** number.

| Bot | Set | Messages right | Conversations fully right |
|---|---|---|---|
| Previous design (travel filter + rules) | development | 66.2 % | 42.9 % |
| **This design (v3)** | development | **97.5 %** | **95.2 %** |
| **This design (v3)** | held-out | **100 %** (33/33) | **100 %** (20/20) |
| v3 with Mistral's reading switched off | development / held-out | 67.5 % / 54.5 % | 42.9 % / 45.0 % |

- Reading the conversation with Mistral adds about **30 points**; without it, the bot falls back to the level of
  the previous design (and keeps working).
- English 95.3 %, French 100 % on development; 100 % for both on held-out.
- The 2 remaining development mistakes: "tmrw" (slang, the bot asks for the date) and "price?" with no context
  (the bot asks for the destination).
- **Automatic tests**: 292 tests (rules, Supervisor decisions, experts, replies, scenarios) + 9 end-to-end tests
  with the real Mistral, all passing.

---

## 11. Limits

- Mistral 7B can misread a message; the checks catch the mistakes that contradict the evidence, not all.
- Slang and abbreviations ("tmrw") are not understood: the bot asks.
- At most two requests per message; refining works on hotels and flights only.
- "hmm" right after an answer can repeat the last search (a simple fix broke a correct case, so it was not kept).
- **Speed**: about 10–40 s per answer on this laptop (Mistral runs mostly on the processor); answers are
  streamed so the user sees the words as they come.
- The memory lives in RAM; no long-term user profile.

**Files:** `src/pipeline/graph.py` (the graph), `state.py` (the state), `understanding.py`, `interpreter.py`,
`supervisor.py`, `experts.py`, `refiner.py`, `clarifier.py`, `chat_agent.py`, `responder.py`, `chatbot.py` (entry
point), `evaluate_conversations.py` + `configs/conversations.yaml` + `data/challenge/conversations*.jsonl`
(evaluation), `eval/metrics/conversations.json` (final numbers), `docs/workflow_explained.md` (long version).
