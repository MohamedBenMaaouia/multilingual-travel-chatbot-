# Presentation script + live demo

Every demo message below was tested on the real bot on 2026-12-07. Times are what was measured on the laptop.

---

## BEFORE THE PRESENTATION (15 minutes early)

1. **Close games and any program that uses the graphics card.** Answers take 5–40 s; with the GPU busy they get
   much slower.
2. **Start the bot.** Open two terminals in the project folder (`C:\Users\medbe\OneDrive\Desktop\travel chatbot`):

   Terminal 1 (the API, the bot itself):
   ```
   C:\Users\medbe\venvs\travel-chatbot\Scripts\python.exe -m uvicorn src.app.api:app --port 8000
   ```
   Wait for `Application startup complete` (about 15 s).

   Terminal 2 (the chat page):
   ```
   C:\Users\medbe\venvs\travel-chatbot\Scripts\python.exe -m streamlit run src/app/ui.py
   ```
   Then open **http://localhost:8501**

3. **Send one practice message** (`hello`) so everything is loaded, then start a **new conversation** (or reload
   the page) so the bot's memory is empty.
4. **Keep open in VS Code as a backup:** `reports/README.md` (results table) and
   `reports/05_langgraph_workflow.md` (the diagram).

### DO NOT TYPE THESE LIVE (they failed in testing)

- `blablabla` as a first message (the reply came in French and was cut off)
- `I need a flight to paris on friday and a hotel there` (Mistral added a wrong sentence at the end)
- `et 500 ?` (it switched the conversation to French)
- Don't continue in the same conversation after the refusal: start a **new conversation** for each demo part.

---

## THE SCRIPT (about 10 minutes)

### 1. Introduction (1 min)

"Good morning. Our project is a **multilingual travel agency chatbot**. A user writes in **English or French** and
the bot answers in the same language, about flights, hotels, local transport, the destination (weather,
activities, visas) and money (currency exchange, trip budget, payment).

The agency sells trips to and from Tunisia, so the data uses Tunisian cities, Tunisian dinars and Tunisian passport
rules.

Everything runs **locally on a laptop**: no paid AI service and no external travel API."

### 2. The problem (1 min)

"A travel chatbot needs to do four things well:

1. know the **language** of the user;
2. find the **places and dates** exactly. 'Jerba après-demain' must become the city Djerba and a real date;
3. understand the **subject**: is it a flight price, a hotel, the weather?
4. follow a **conversation**: 'and in Tozeur?' or 'anything cheaper?' only make sense with the memory of what came
   before.

And it must **never invent facts**, like a price or a timetable."

### 3. The models (2 min)

"We used one model for each of these jobs:

- **Language detection: lid.176**, Facebook's pretrained fastText model. We didn't train it; we evaluated it on
  our messages: **99.8 %** correct.
- **Places and dates: XLM-RoBERTa**, a multilingual transformer that we **fine-tuned on Google Colab**. It labels
  every word as a place, a date or nothing: **99.2 % F1**, and **92.4 %** on places and dates it had never seen.
  Rules then turn the words into values: 'jerba' becomes Djerba, 'après-demain' becomes a date.
- **Subject: a neural network (MLP) on TF-IDF features**, trained from scratch on our dataset, choosing among
  **15 subjects**: **91.5 %** correct.
- **Understanding the conversation: Mistral 7B**, a local language model, used with a prompt. It says what the
  user is doing: a new question, a follow-up, a correction, small talk, off-topic. It is also our travel filter:
  **97.8 %** correct, replacing the One-Class SVM of the brief.

We built a dataset of **3,013 messages** in both languages, split into train, validation and test, with a test set
kept untouched for the final evaluation."

### 4. The workflow (2 min)

*(Show the diagram in the "Thinking…" box of the app, or in `reports/05_langgraph_workflow.md`.)*

"To combine them we used **LangGraph**, a library that builds the chatbot as a **graph** of steps sharing one
state. There are four stages:

1. **Understanding**: the four models read the message in parallel.
2. **The Supervisor**: plain code that checks Mistral's reading against the other models and the memory, then
   decides what to do. Every decision is explained in one line.
3. **The workers**: five travel experts get the data from our travel data tools; a **Refiner** filters results
   already found; a **Clarifier** asks for missing information; a **Chat agent** handles greetings and off-topic
   messages.
4. **The Responder**: Mistral writes the answer **only from the data**, and code checks that **every number and
   every weekday** is real. If not, the bot shows the data itself.

The key idea: **facts come only from the data**, places and dates only from our models, and the language model is
**checked by code**. And the bot **remembers the conversation**."

### 5. Live demo (3–4 min)

*Answers take 5–40 seconds. While Mistral writes, open the **"Thinking…"** box and explain the steps: the waiting
becomes part of the demo.*

#### Part A: a conversation with memory (English)

**Type:** `I'm looking for a hotel in hammamet`
→ Bot: "For which date?" (5 s)
**Say:** "The NER found Hammamet, both the classifier and Mistral say hotel_search, but a hotel needs a date. The
Supervisor sends it to the Clarifier, which asks **one** question."

**Type:** `this friday`
→ Bot: the 5 hotels of Hammamet for Friday, December 11, with prices and ratings (about 40 s)
**Say:** "'This friday' alone means nothing. The bot remembers it was waiting for a date, so it's the answer. The
date is computed by our rules, and the weekday is written by code, because Mistral gets weekdays wrong."

**Type:** `anything cheaper?`
→ Bot: the 3 cheapest of those hotels (about 30 s)
**Say:** "No new search here. The **Refiner** re-sorts the results kept in memory, with plain code, so nothing can
be invented."

**Type:** `one with a pool?`
→ Bot: only the hotels with a pool (about 25 s)
**Say:** "Same thing: it filters the remembered hotels by facility."

#### Part B: French, follow-up and refusal (start a NEW conversation first)

**Type:** `quel temps fait-il à Djerba en juillet ?`
→ Bot: Djerba in July, 24–33 °C, sea at 26 °C (about 20 s)
**Say:** "Same bot, now in French: the language is detected and the answer is in French."

**Type:** `et à Tozeur ?`
→ Bot: Tozeur in July, 26–41 °C (about 20 s)
**Say:** "A follow-up: same subject, same month, new city. Tozeur is in the desert: hotter, and no sea. Our data is
generated to be realistic."

**Type:** `donne-moi une recette de couscous`
→ Bot: a polite refusal, in French (5 s)
**Say:** "Off-topic is refused, with a fixed message. Mistral once refused a recipe and then wrote it anyway, so this
refusal is never written by Mistral."

#### Part C (optional, if there's time): two requests in one message (start a NEW conversation first)

**Type:** `a flight to rome on saturday and a hotel there`
→ Bot: the flight Tunis → Rome on Saturday, December 12, then 4 hotels in Rome (about 60 s, the slowest)
**Say:** "Two requests in one message: the Supervisor starts the **flights expert and the hotels expert in
parallel**, and the Responder writes one answer after the other."

### 6. Results (1 min)

"To evaluate the whole bot, we wrote **multi-turn conversations** and checked, message by message, whether the bot
did the right thing.

- The previous version of our workflow handled **66 %** of the messages correctly.
- The new workflow handles **97.5 %** of the development conversations.
- It handles **100 % of 20 held-out conversations**, written before any tuning.
- Without Mistral's understanding call, the same code falls back to about 67 %, so reading the conversation is what
  makes the difference.

The project also has about **300 automatic tests**."

### 7. Limits and conclusion (1 min)

"The limits:

- **Speed**: 10–40 seconds per answer, because a 7-billion-parameter model runs on a 4 GB laptop GPU. That's why
  answers are **streamed** word by word.
- **Slang** like 'tmrw' isn't understood: the bot asks instead of guessing.
- The final evaluation on the **test set** is still to do.

To conclude: we combined **pretrained, fine-tuned and from-scratch models** with an **LLM**, in an **agentic
LangGraph workflow** where the LLM understands and writes, but **code decides and checks**. Thank you."

---

## IF SOMETHING GOES WRONG

| Problem | What to do |
|---|---|
| An answer is very slow | Open the "Thinking…" box and explain the steps while it finishes |
| The page shows an error | Check Terminal 1 (the API) is still running; reload the page |
| A strange answer | "That's exactly why every answer is checked: the debug view shows what each model understood." Then show the route reason in the "Thinking…" box |
| Nothing works | Show `reports/05_langgraph_workflow.md` and the results table in `reports/README.md` |

---

## QUICK NUMBERS (if asked)

| Part | Result |
|---|---|
| Language detection (lid.176) | 99.8 % on train + val; 95 % on hard and very short messages |
| Travel filter / understanding call (Mistral) | 97.8 % accuracy; F1 93.1 % on "not travel"; 8 of 387 travel messages refused |
| Subject classifier (MLP on TF-IDF) | 91.5 % accuracy, 91.6 % macro F1, 95.9 % category accuracy |
| NER (XLM-RoBERTa) | 99.2 % F1 on val; 92.4 % on unseen places and dates |
| Whole bot | 97.5 % of messages (development), 100 % (held-out); previous design 66.2 % |
| Dataset | 3,013 messages (en 1,499 / fr 1,514); train 2,107 / val 456 / test 450 |
| Tests | 292 + 9 end-to-end with the real Mistral |
