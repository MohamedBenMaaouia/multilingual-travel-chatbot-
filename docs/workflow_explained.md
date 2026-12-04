# How the chatbot works: the whole workflow, explained

This document explains, step by step, what happens between the moment a user sends a message and the moment the
bot answers: who reads the message, who decides what, where the information comes from, what the bot remembers,
and what happens when something goes wrong. It explains the workflow, not the code. The file names are given only
so you can find each part.

Version 3 (2026-12-04): the version with the **Conversation Understanding call** (Mistral reads the whole
conversation), the **Refiner** ("anything cheaper?") and **two requests in one message**.

---

## 1. What the bot does

The bot is the assistant of a travel agency that sells trips to and from Tunisia. A user writes in **English or
French**. The bot answers **in the same language**, about:

| Category | What the user can ask |
|---|---|
| Flights | flights on a route and a date, ticket prices, baggage rules of an airline |
| Accommodation | hotels in a city, their prices, their facilities (pool, wifi, spa...) |
| Local transport | car rental, airport taxis and transfers, buses / trains / louages |
| Destination | weather (monthly climate), things to do, visas and documents (Tunisian passport) |
| Money | currency exchange, the total cost of a trip, how to pay at the destination |

These are the **5 categories × 3 subjects = 15 subjects** of the project. All the facts (prices, timetables,
temperatures, visa rules) come from **our own data files** (`data/mock_api/`), never from the language model's
memory and never from the internet.

---

## 2. The big picture: 4 stages

Every message goes through the same 4 stages. The diagram is drawn from the real graph (LangGraph).

```mermaid
flowchart TD
    M([User message]) --> U

    subgraph U ["① UNDERSTANDING: read the message"]
        direction TB
        L["Language<br/>(lid.176)"]
        E["Places, dates, amounts<br/>(XLM-R NER + rules)"]
        C["Subject guess<br/>(MLP classifier)"]
        I["What is the user doing?<br/>(Mistral reads the conversation)"]
        E --> C
        E --> I
    end

    U --> S{"② SUPERVISOR<br/>checks Mistral's reading<br/>against the evidence,<br/>decides the route"}

    S -->|"something is missing"| Q["Clarifier<br/>asks ONE question"]
    S -->|"small talk / off-topic / unclear"| CH["Chat agent"]
    S -->|"'anything cheaper?'"| R["Refiner<br/>re-sorts the last results"]
    S -->|"one or two requests"| X["Travel experts (5)<br/>call the data tools<br/>(in parallel if two)"]

    R --> W["④ RESPONDER<br/>Mistral writes the answer from the data,<br/>code checks it"]
    X --> W
    Q --> END([Reply])
    CH --> END
    W --> END
```

In one sentence per stage:

1. **Understanding**: four readers look at the message at the same time. Three of them read the message alone
   (language, places/dates/amounts, subject). The fourth, Mistral, reads it **with the memory of the
   conversation** and says what the user is doing (a new question, a follow-up, a correction...).
2. **Supervisor**: checks what Mistral said against the facts found by the other readers and against the memory,
   then decides what happens next. It is plain code: every decision is explained in one line (`route_reason`).
3. **The workers**: the 5 **travel experts** get the data; the **Refiner** filters results already found; the
   **Clarifier** asks for missing information; the **Chat agent** handles greetings, thanks and off-topic messages.
4. **Responder**: Mistral turns the data into a short natural answer in the user's language; code then checks
   that every number and every weekday in it is real. If not, the bot shows the data itself instead.

---

## 3. Who decides what (the key idea)

The project uses three kinds of "brains", and each one only does what it is good at:

| Kind | Parts | Good at | Not trusted with |
|---|---|---|---|
| **Our trained / measured models** | lid.176 (language), XLM-R NER + rules (places, dates, amounts), MLP classifier (subject) | precise, fast, measured on our data: exact place names (jerba → Djerba), exact dates ("après-demain" → 2026-11-27), amounts | anything that needs the conversation: they read one message alone |
| **Mistral 7B** (local LLM) | the Conversation Understanding call, the Responder, the Chat agent | understanding what a message means *in the conversation*; writing natural sentences | facts, numbers, dates, the language of the reply, the final decision |
| **Plain code** | Supervisor, experts, Refiner, Clarifier, the checks | rules that must always hold; explainable; instant | understanding free text |

So:

- **Facts** come only from the data files, through the experts' tools.
- **Places, dates and amounts** come only from NER + rules (Mistral never invents a city or a date).
- **What the user is doing** is read by Mistral, then **checked by code**.
- **The reply language** is decided by code (lid.176 + a rule), never by Mistral.
- **Every number and weekday** Mistral writes is checked by code before the user keeps it.

Why not simply give the whole conversation and the data files to Mistral and let it answer? It was considered.
On this laptop Mistral writes about 9 words per second, and a 7-billion-parameter model is weak at exactly the
precise parts (it gets weekdays wrong, can mix two cities, can invent a price). Without the models and the checks,
nothing would catch these mistakes, and the prompt would grow longer (slower) with every message.

---

## 4. The memory: what the bot remembers

The bot keeps **one memory per conversation** (LangGraph's checkpointer, one `thread_id` per conversation; in RAM,
so restarting the app forgets everything). Two conversations never see each other.

**Kept between messages (the memory):**

| Item | Example | Written by | Used for |
|---|---|---|---|
| Conversation language | `fr` | Supervisor | every reply and question |
| Current subject | `hotel_search` | Supervisor | follow-ups ("and in Sousse?") |
| Known information | place = Hammamet, date = 2026-11-27, nights = 3 | Supervisor | not asking twice; corrections |
| The question we are waiting for | "date", asked 1 time | Supervisor | recognising the answer ("friday") |
| Last results | the 6 hotels of Hammamet found last time | Responder | "anything cheaper?", "one with a pool" |
| Messages not understood in a row | 1 | Supervisor | the help message after 2 |
| History | every user and bot message | each turn | Mistral's view of the last bot message |

**Rewritten for every message:** what the readers found (the "message card"), Mistral's reading, the route and
its reason, the results of this message, the reply and its checks, the timings.

Information is **never forgotten by itself**: a new value simply replaces the old one ("no, the day after" only
changes the date). A new subject keeps the known place, so "what's the weather like there?" after a flight
question uses the flight's destination.

---

## 5. Stage ① Understanding: reading the message

Four readers. They run **in parallel** where possible (LangGraph runs all the nodes that are ready at the same
time):

```
round 1:   language (lid.176)            places, dates, amounts (NER + rules)
round 2:   subject guess (classifier)    Mistral's reading            <- both need the places and dates
```

### 5.1 Language: lid.176

Facebook's pretrained language identifier. We only read its two probabilities, English and French, and compute a
confidence = the larger one divided by their sum. Measured: 99.8% right on train + val, 95% on short messages.

**The conversation language rule** (in the Supervisor): the first message sets the language of the conversation;
after that, only a confident detection (≥ 0.80) changes it. So "demain" (too short to be sure) does not switch a
French conversation to English, but "sorry, can we speak English?" does.

### 5.2 Places, dates, amounts: XLM-R NER + rules

Two steps:

1. **The NER model** (XLM-RoBERTa, fine-tuned by us on Colab) finds **where** the places and dates are in the
   text. Measured: 99.2% F1 on val.
2. **The rules** say **what they mean**:
   - the canonical place: jerba / Djerba / djerbaa → `Djerba`, whether it is a city, a country or a region, and
     its role (origin "from Tunis", destination "to Paris", or just a location);
   - the date as a real date, from today: "après-demain" → 2026-11-27; "du 10 au 12 décembre" → 10 and 12
     December;
   - currencies and amounts ("200 euros", "50 dt"), counts ("3 nuits", "on est 4"), airlines ("Tunisair").

   A place written almost right ("sousee") gets the status **ask**: the bot will ask which place was meant rather
   than guess.

### 5.3 Subject guess: the classifier

An MLP on TF-IDF features, trained by us on the 15 subjects. It reads the message with places and dates replaced
by `<LOC>` and `<DATE>`, so it learns the intent, not city names. It gives its best two guesses with
probabilities. Measured: 91.5% right on val. It only sees the message alone.

### 5.4 Mistral's reading: the Conversation Understanding call

This is the reader that sees the conversation. Mistral receives four things, written as short lines:

```
Memory: subject hotel_search · known: place=Hammamet, date=2026-11-27 · waiting for: nothing ·
        last results: 6 hotels in Hammamet
Bot's last message: Here are the cheapest hotels in Hammamet for Friday, November 27...
Found in the message: nothing
New message: anything cheaper?
```

It answers with a **fixed format**, forced by a JSON schema (Ollama only lets it write something that matches):
`{"kind": "refine", "subject": "hotel_search"}`. The **kind** is one of 9:

| Kind | Meaning | Example |
|---|---|---|
| `new_request` | a travel question on a subject | "flights to paris on friday" |
| `answer` | the answer to the question the bot asked | bot: "For which date?" → "friday" |
| `follow_up` | the same subject again, with another place / date / amount | "and in Sousse?" |
| `correction` | the user corrects something | "no, the day after tomorrow" |
| `refine` | another choice among the results just shown | "anything cheaper?", "one with a pool?" |
| `two_requests` | two subjects in one message | "a flight to Rome and a hotel there" |
| `small_talk` | greeting, thanks, goodbye | "merci, au revoir" |
| `off_topic` | not about travel, even if it names a city | "give me a recipe from Sfax" |
| `unclear` | impossible to tell | "hmm" |

The prompt has a short definition of the 15 subjects and the 9 kinds, and 11 solved examples (written by hand,
in both languages, none taken from the test conversations). Temperature 0: the same input always gives the same
answer.

**What Mistral does NOT do here:** it does not extract places or dates (it is shown what NER + rules found), and it
does not decide the route. Its reading is an opinion that the Supervisor checks.

**This call replaces the old travel filter.** The filter asked Mistral only "travel or not?" about the message
alone, so "demain" or "and in Sousse?" made no sense to it. The new call answers that question too (small talk
and off-topic = "not travel") at about the same cost: one call per message.

**If the call fails** (Ollama down, a broken answer), the reading is empty and the Supervisor uses its previous
rules (section 6.3). The bot keeps working.

---

## 6. Stage ② The Supervisor: deciding

The Supervisor is plain code. It does three things.

### 6.1 Turn the evidence into values

What this message brings, from NER + rules: "flight from tunis to paris on friday" → origin = Tunis, destination =
Paris, date = 2026-11-27. A lone place in a flight question is the destination ("vol paris"). After a currency
question, a bare number is the new amount ("et 250 ?").

### 6.2 Decide the kind of message: Mistral's reading, checked

Mistral is good at reading a conversation, but a 7B model can be wrong. So the Supervisor follows Mistral **unless
the evidence or the memory says otherwise**. The checks, in order:

| Check | Why | Example |
|---|---|---|
| **The answer to our question is an answer.** If the bot is waiting for a date and the message contains a date, it is the answer, whatever Mistral said (unless Mistral sees a brand-new request). | The evidence is certain; this was the old filter's worst mistake. | waiting for "date" → "demain" → answer |
| **Off-topic or unclear, but the classifier is sure (≥ 95%) → a travel request** with the classifier's subject. | Mistral sometimes reads a transport, payment or baggage question as off-topic, and refusing a real customer is the worst error. The classifier reaches 95% on only 4 of the 323 off-topic messages of the train set (1.2%), so this rarely lets an off-topic message through. | "what about buses in tunis?" (classifier 99% public transport) → answered |
| **Otherwise, off-topic is refused.** | Mistral sees the whole message; the old rules took "a recipe from Sfax" for a weather follow-up because it names a city. | "give me a recipe from sfax" (classifier 41%) → refusal |
| **Small talk or "unclear" that brings a place or a date is a request.** | A value is evidence of a travel request. | "thanks! and in nabeul?" → follow-up |
| **A "follow-up" that brings nothing new and is small talk is small talk.** | Otherwise the bot would run the same search again. | "merci beaucoup !" after a flight answer → a friendly reply |
| **"Refine" needs something to refine**: results in memory that can take the wish, and no new place or date. A refinement detected by its words also counts if Mistral said follow-up, correction or unclear. | Without results there is nothing to re-sort; a new place means a new search. | "anything cheaper?" with no results → unclear |
| **"Cheaper than X" with an amount is a new search with a budget**, not a re-sort. | The data tool can filter by price. | "moins de 200 dinars ?" → hotels ≤ 200 TND |
| **A follow-up needs a subject in memory**, otherwise it is a new request. | Nothing to follow. | first message "and in sousse?" |
| **A follow-up changes subject only if the classifier agrees.** | Mistral alone must not move "and in tozeur?" from weather to activities. | "et pour les hôtels là-bas ?" → hotels (classifier agrees) |
| **Two requests must be two real subjects.** "Flights + flight prices" is one search. | Same tool, same answer. | |
| **The subject of a new request**: Mistral's subject if it is one of the classifier's two guesses; otherwise the classifier's if it is sure (≥ 60%); otherwise Mistral's. | Two independent readers that agree are the most reliable; the classifier is measured (91.5%) and wins when it is sure. | "can I pay by card there?" → payment_methods |

Every decision is written in one line, for example
`refine (Mistral: refine; refine the last results: cheaper) -> refiner` or
`follow_up (Mistral: small_talk, but the message brings place, place_kind) -> destination`.

### 6.3 If Mistral failed: the previous rules

Without a reading, the Supervisor uses the rules of the previous version (they are also measured as the baseline):

- **A**: the bot is waiting for something and the message contains it → answer.
- **B**: a subject is in memory, the message brings new values and no clearly new subject → follow-up.
- **C**: otherwise, the travel filter said "not travel" → chat; the classifier is unsure (< 60%) → "unclear";
  else a new request with the classifier's subject.

### 6.4 Act on the kind

```mermaid
flowchart TD
    K{kind} -->|small_talk| CH1["Chat agent: short friendly reply"]
    K -->|off_topic| CH2["Chat agent: fixed polite refusal"]
    K -->|unclear| U{"2nd time in a row?"}
    U -->|no| CH3["Chat agent: 'what do you need for your trip?'"]
    U -->|yes| CH4["Chat agent: examples of what the bot can do"]
    K -->|refine| RF["Refiner"]
    K -->|"answer / follow_up / correction /<br/>new_request / two_requests"| V["new values replace the old ones"]
    V --> D{"a doubtful place?"}
    D -->|yes| Q1["Clarifier: 'which place did you mean?'"]
    D -->|no| M{"required information missing<br/>for the (first) request?"}
    M -->|"yes, asked < 2 times"| Q2["Clarifier: one question"]
    M -->|"no (or asked twice already)"| T{"two requests?"}
    T -->|"one"| X1["its expert"]
    T -->|"two, both complete"| X2["two experts in parallel"]
    T -->|"two, the 2nd misses information"| X3["the first expert;<br/>the question for the 2nd comes after the answer"]
```

**Required information** (everything else has a default, see section 7.1):

| Subjects | Required |
|---|---|
| flight_search, flight_price | destination |
| baggage | airline |
| hotel_search, hotel_price | a city and a date |
| hotel_facilities, weather, activities, transfer_taxi, public_transport | a city |
| visa_documents, trip_cost, payment_methods, car_rental | a place (city or country) |
| exchange_rate | the currency to change |

A **city** is required where our data is per city: "the weather in Italy" gets "Which city?".

**At most 2 questions per missing item.** After two questions without an answer, the bot answers with what it has
(and says what is missing) instead of asking forever.

**Two requests, second one incomplete:** "the weather in Rome and a hotel there" → the bot answers the weather,
then asks "For which date?" for the hotel. The memory now waits for the hotel's date, so the user's next message
("friday") completes the hotel request.

---

## 7. Stage ③ The workers

### 7.1 The 5 travel experts

Flights, Hotels, Destination, Money, Local transport. Each one is plain code that does four things:

1. **Defaults** for the optional information nobody gave, remembered so the answer can say "I assumed...".
2. **Choose the data tool** of the subject (a fixed choice).
3. **Translate** the known information into the tool's inputs (the place becomes the tool's "city").
4. **Call the tool** and keep its answer as the **result**: subject, tool, inputs, defaults used, data.

| Subject | Data tool | Defaults when not given |
|---|---|---|
| flight_search, flight_price | `search_flights` | from Tunis; no date → the weekly timetable |
| baggage | `get_baggage_rules` | |
| hotel_search, hotel_price | `search_hotels` | 1 night; an amount in the message = the maximum price per night |
| hotel_facilities | `search_hotels` | today, 1 night |
| weather | `get_weather` | today's month |
| activities | `get_activities` | |
| visa_documents | `get_visa_info` | (Tunisian passport) |
| exchange_rate | `get_exchange_rate` | into dinars (into euros if changing dinars) |
| trip_cost | flights + hotels combined | from Tunis, in 30 days, 7 nights, 1 person; one room per 2 people |
| payment_methods | `get_payment_info` | |
| car_rental | `get_car_rental` | |
| transfer_taxi | `get_airport_transfer` | |
| public_transport | `get_public_transport` | |

"Nothing found" is a normal result (with a reason, e.g. "this route only flies in summer"): the Responder explains
it.

**Two requests run in parallel.** The Supervisor starts one expert per request, each with its own task (LangGraph's
`Send`). "A flight to Paris on Friday and a hotel there" starts the Flights expert and the Hotels expert at the
same time, and the Responder waits for both.

### 7.2 The Refiner

For "anything cheaper?", "one with a pool?", "the earliest one?". The memory keeps the **full** last results
(every hotel of the city, every flight of the day), so the Refiner re-sorts or filters them with plain code: no
new search, no LLM, nothing can be invented.

| Wish (words in the message, en / fr) | Works on | What it does |
|---|---|---|
| cheaper, moins cher | hotels, flights | the 3 cheapest |
| best rated, mieux noté | hotels | the 3 best rated |
| 4 stars, luxe, étoiles | hotels | only N-star hotels, or the most stars first |
| pool, spa, breakfast, piscine, plage... | hotels | only hotels with that facility |
| earliest, plus tôt / latest, plus tard | flights | by departure time |
| checked bag, bagage, soute | flights | only flights with a checked bag included |
| direct, sans escale | flights | only direct flights |
| an airline name | flights | only that airline |

If nothing matches ("a 5-star hotel" when there is none), the result says so, and the Responder explains it.

### 7.3 The Clarifier

Asks **one fixed question** in the conversation's language, chosen by the Supervisor: "For which date?" /
"Pour quelle date ?", "Which city?", "Which airline are you flying with?", "I didn't understand which place you
mean...". No LLM: instant. The turn ends there. The user's answer comes back as a normal message and goes through
the whole Understanding stage (so "vendredi" is turned into a real date), and the Supervisor recognises it as the
answer.

### 7.4 The Chat agent

| Kind | Reply |
|---|---|
| small talk | Mistral writes one or two friendly sentences and offers help with the trip (streamed) |
| unclear | Mistral asks what the user needs for the trip (streamed) |
| help (2nd unclear message in a row) | a **fixed** message with 5 examples of requests, so the user is not stuck |
| off-topic | a **fixed** polite refusal listing what the bot can do. Not written by Mistral, because Mistral sometimes wrote "I can only help with travel" and then answered anyway (a whole recipe) |

---

## 8. Stage ④ The Responder: writing the answer

For each result (two if there were two requests), one after the other:

1. **Keep what answers the question**: the 5 cheapest hotels or flights; hotel facilities only for a facility
   question.
2. **Write the dates in words, by code**, in the user's language: 2026-11-27 → "Friday, November 27" /
   "vendredi 27 novembre"; for the climate (a monthly average) only the month: "juillet". Mistral 7B cannot work
   out weekdays (it wrote "samedi 27 novembre" for a Friday), so it is only asked to copy them.
3. **Ask Mistral** to write the answer from: the latest message, the **request** (subject + the exact inputs given
   to the tool), the **defaults** used, the **dates in words** and the **data**. The instructions: use only
   the data, answer only the request (never another city from earlier in the conversation), say the defaults,
   reply in the conversation's language. Six solved examples show the style. The words are **streamed**: the user
   sees them while Mistral writes.
4. **Check the answer**:
   - **numbers**: every number in the answer must exist in the data, the inputs, the defaults or the user's last
     messages (small counts 0–10 are allowed). One invented number → the answer is replaced.
   - **weekdays**: every weekday in the answer must be one of the dates' weekdays (or written by the user, or in
     the data). A wrong weekday → the answer is replaced.
   - **language**: lid.176 on the answer. Only flagged in the debug panel (not replaced).
5. **Fallback, the "data card"**: if Mistral fails, takes more than 150 s, or a check fails, the bot shows the data
   itself as short lines (dates in words too). Less pleasant, but never wrong.

If the Supervisor asked for it (a second request missing information), the Clarifier's question is added after
the answer.

---

## 9. What happens when something goes wrong

| Problem | What the bot does |
|---|---|
| Ollama / Mistral down during understanding | the Supervisor uses the previous rules (A / B / C) |
| Mistral's reading is broken or not one of the 9 kinds | same as above |
| Mistral's reading contradicts the evidence | the checks of section 6.2 overrule it |
| A place is doubtful ("sousee") | the bot asks which place was meant |
| Required information missing | one question, at most twice; then an answer with what is known |
| Two messages in a row not understood | examples of what the bot can do |
| The data has nothing | the answer explains why (season, no hotel under that price...) and what exists |
| Mistral invents a number or a weekday | the answer is replaced by the data card |
| Mistral down while writing | the data card (travel answers) / a fixed friendly sentence (chat) |
| An off-topic request | a fixed refusal, never an answer |

---

## 10. Worked conversations

Today is Wednesday 25 November 2026 in all examples (the date used by the tests).

### 10.1 A hotel: a missing date, then refining the results

| User | ① Understanding | ② Supervisor | ③ ④ Reply |
|---|---|---|---|
| "I'm looking for a hotel in hammamet" | place Hammamet (city) · classifier hotel_search · Mistral: new_request hotel_search | the subjects agree → hotel_search; a date is required and missing | Clarifier: "For which date?" (memory: waiting for "date") |
| "this friday" | date 2026-11-27 · Mistral: answer | the date we asked for is in the message → answer | Hotels expert: `search_hotels(Hammamet, 27 → 28 Nov)`, 1 night by default; Responder: "For Friday, November 27 in Hammamet, here are the cheapest hotels... I counted one night." |
| "anything cheaper?" | nothing found · Mistral: refine | results in memory + a "cheaper" wish + no new place or date → refine | Refiner: the 3 cheapest of the hotels already found; Responder lists them |
| "one with a pool?" | nothing found · Mistral: refine | refine (facility: pool) | Refiner keeps only hotels with a pool |

### 10.2 Weather, an off-topic message, then back to the subject

| User | ① | ② | Reply |
|---|---|---|---|
| "weather in sfax tomorrow?" | Sfax · 2026-11-26 · Mistral: new_request weather | weather, all required information known | Destination expert → the climate of Sfax in November |
| "give me a good recipe from sfax" | Sfax · Mistral: off_topic | refuse; **the memory is not touched** | the fixed refusal. (The previous version took it for a weather follow-up: it names a city.) |
| "and in gabes?" | Gabes · Mistral: follow_up weather | the subject in memory is still weather → Gabes, same date | the climate of Gabès in November |

### 10.3 Two requests in one message

| User | ① | ② | Reply |
|---|---|---|---|
| "I need a flight to paris on friday and a hotel there" | Paris (destination) · 2026-11-27 · Mistral: two_requests flight_search + hotel_search | two different tools, both complete | Flights and Hotels experts **in parallel**; the Responder writes the flights answer, then the hotels answer |

### 10.4 A correction

| User | ① | ② | Reply |
|---|---|---|---|
| "un hôtel à Mahdia à partir de vendredi pour 2 nuits" | Mahdia · 2026-11-27 · 2 nights | hotel_search | hotels 27 → 29 November |
| "non, 4 nuits" | 4 nights · Mistral: correction | only the number of nights changes | hotels 27 November → 1 December (the previous version sent this to the chat) |

### 10.5 Not understood twice

| User | Reply |
|---|---|
| "hmm" | Mistral: unclear → "I didn't quite understand. What would you like to know about your trip?" |
| "the thing from before" | unclear again (2nd in a row) → the fixed help message with 5 example requests |

---

## 11. Measured results

All numbers come from scripts that write their own run folder (`runs/…`); the final ones are copied to
`eval/metrics/conversations.json` and `eval/metrics/travel_filter_llm.json`. The test set was not used.

### 11.1 Whole conversations

How it is measured: the conversations are played through the real graph, message by message, with the
memory on. For each message we check **what the bot did**: it answered the right subject(s) with the right
tool arguments (city, dates, number of people...), asked for the right missing information, refused, chatted,
said it did not understand, or showed the help message. Mistral's answer *writing* is switched off during
these runs (the fallback answers are used): we measure understanding and actions, not wording.

Two sets of conversations, both in English and French:

- **Development set**: 42 conversations, 80 messages. It was also used to improve the prompt and the
  checks, so its score is **optimistic**.
- **Held-out set**: 20 conversations, 33 messages, written **before** any tuning and run once at the end.
  This is the honest number.

| Bot | Set | Messages right | Conversations fully right |
|---|---|---|---|
| Previous design (v2.1: travel filter + rules A/B/C) | development | 66.2% (53 / 80) | 42.9% (18 / 42) |
| **This design (v3)** | development | **97.5%** (78 / 80) | **95.2%** (40 / 42) |
| **This design (v3)** | held-out | **100%** (33 / 33) | **100%** (20 / 20) |
| v3 with Mistral's reading switched off (= its fallback) | development | 67.5% (54 / 80) | 42.9% (18 / 42) |
| v3 with Mistral's reading switched off (= its fallback) | held-out | 54.5% (18 / 33) | 45.0% (9 / 20) |

What the table says:

- **Reading the conversation with Mistral is what makes the difference**: the same code with that one call
  switched off falls back to the level of the previous design (about 2 messages out of 3 right). The
  checked reading adds about 30 points.
- **The fallback still works**: if Mistral fails, the bot does not break; it answers like the previous version.
- Per language (development, v3): English 95.3% of messages (41 / 43), French 100% (37 / 37). Held-out:
  100% in both languages.
- The 2 development messages still wrong: "tmrw" (an abbreviation that is not in the date lexicon: the bot asks
  for the date, by design, see §12) and "price?" with nothing else in the conversation (the bot asks for the
  destination instead of the expected subject).
- **The Supervisor's checks matter**: on the development set it overruled Mistral's reading on 9 of 80
  messages, and each time the corrected decision was the right one (most often Mistral said "refine" for a
  follow-up that brings a new city or date).
- Same input, same result: two runs of the development set gave identical decisions (temperature 0).

### 11.2 Travel or not, message by message (Module 2)

The understanding call also replaces the old travel filter, so it was evaluated the same way as the filter:
each validation message **alone** (no memory), "small talk" or "off-topic" = not travel, every other kind =
travel. Validation set: 456 messages (387 travel, 69 not travel); challenge set: 40 messages.

| | Old filter (v3) | Understanding call (v4) |
|---|---|---|
| Accuracy (val) | 96.5% | **97.8%** |
| F1 on "not travel" (val) | 89.5% | **93.1%** |
| Travel messages refused (val) | 15 (3.9%) | **8 (2.1%)** |
| Not-travel messages let through (val) | 1 | 2 |
| English / French accuracy (val) | 96.9% / 96.1% | 97.3% / 98.3% |
| Challenge set | 40 / 40 | 40 / 40 |

Most of the 8 refused messages are payment questions about the agency itself ("which payment methods do you
accept?"). **In the bot**, the Supervisor turns an "off-topic" reading back into a request when the classifier
is at least 95% sure (§6.2). Re-applying that check to the same messages leaves **1 travel message refused**
("Est-ce que le restaurant propose des menus végétariens ?") and **4 non-travel messages let through**,
accuracy about 98.9%. This is the trade-off we want: refusing a real customer is the worst mistake, while a
non-travel message that slips through only gets a "I could not find this" answer.

### 11.3 Speed

These measurements were taken while another program was using most of the laptop's 4 GB graphics card, so
Mistral ran almost entirely on the processor, about 2.5 times slower than normal. **The speeds below are
pessimistic and should be measured again with the graphics card free.**

| What | Time per message (answer writing excluded) |
|---|---|
| Previous design, development set | 4.1 s (measured before the graphics card was busy) |
| This design, held-out set | 7.8 s |
| This design, development set (run at the same time as another evaluation) | 13.9 s |
| Understanding call alone, val (vs 1.5 s for the old filter, measured with the card free) | 5.8 s |

The understanding call reads a longer prompt than the old filter (about 1,450 tokens (word pieces) instead of 665:
the memory, the bot's last message and 11 examples), so it costs about one extra second with a free card.

### 11.4 Automatic tests

The repository's tests check every piece separately (rules, Supervisor decisions on Mistral's readings,
interpreter, Refiner, experts, replies, scenarios) and the whole bot with the real Mistral (`pytest -m slow`).
They all pass; the exact counts are in `CLAUDE.md`.

---

## 12. Limits (what the bot does not do well)

- **One small LLM reads the conversation.** Mistral 7B can misread a message; the checks catch the mistakes that
  contradict the evidence, not all of them (a wrong subject that both Mistral and the classifier agree on is
  kept).
- **Slang and abbreviations** ("tmrw", "dmain") are not in the lexicons, by choice (no slang list): the bot asks
  for the information instead.
- **A filler after an answer** ("hmm" right after a result) can be read as a follow-up and repeat the last search
  instead of saying "I didn't understand". A simple fix was tried and broke a correct case, so it was not kept.
- **Refining works on hotels and flights** (the only results that are lists). "Something cheaper" after a weather
  question is not understood as a refinement.
- **At most two requests per message**, and both share the same places and dates.
- **Speed**: every Mistral call is the main cost (~9 words per second on this laptop's 4 GB GPU, much slower when
  another program uses the GPU). The understanding call adds about a second compared with the old filter; long
  answers take 10–40 s, streamed.
- **Memory lasts as long as the app runs** (RAM), one conversation per `thread_id`; no long-term user profile.
- **The 42 development conversations were also used to improve the prompt**, so their score is optimistic; the 20
  held-out conversations were written before any tuning and run once at the end.

---

## 13. Words used in this document

| Word | Meaning |
|---|---|
| LangGraph | the library that runs the workflow as a graph of steps ("nodes") sharing one state |
| Node | one step of the graph (a reader, the Supervisor, an expert...) |
| State | everything the nodes share for one message: the message card, the memory, the results, the reply |
| Checkpointer | saves the state after each message, one saved state per conversation (`thread_id`) |
| `Send` | LangGraph's way to start the same or different nodes several times in parallel, each with its own input |
| Message card | what the Understanding readers found in one message |
| Few-shot examples | solved examples put in a prompt so the LLM copies the format and style |
| JSON schema (forced) | Ollama only lets Mistral write an answer that matches a fixed format |
| Temperature 0 | the LLM always picks its most likely word: the same input gives the same output |
| Fallback | the safe answer used when the normal path fails |
| Data card | the fallback for travel answers: the data shown as short lines |
| Streaming | sending the answer word by word while it is being written |
