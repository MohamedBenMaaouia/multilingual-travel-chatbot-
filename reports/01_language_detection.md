# Report 1 — Language detection (lid.176)

**Module 1 of the project.** The chatbot must answer in the language of the user (English or French). This model
tells which of the two languages a message is written in.

| | |
|---|---|
| Model | Facebook's pretrained **fastText lid.176** (compressed version `lid.176.ftz`, 938 KB) |
| Trained by us? | **No.** It is used as it is. We only **evaluated** it on our data. |
| Main result | **99.8 %** correct on 2,563 of our messages (train + val), **95 %** on hard and very short messages |
| Speed | 0.1 ms per message, on the processor |

---

## 1. Why this model

The task is simple (2 languages) but the messages are hard: chat messages are short, full of city names that look
neither English nor French ("Djerba", "Sousse"), and sometimes have no accent ("Apple Pay marche a Kelibia ?").

We chose a **pretrained** model instead of training our own because:

- lid.176 was trained by Facebook on millions of sentences (Wikipedia, Tatoeba, SETimes) in 176 languages; our
  dataset has only ~3,000 messages;
- it is tiny (938 KB) and very fast (0.1 ms), so it adds nothing to the bot's response time;
- training a language detector on our own data would teach it our templates rather than the languages.

The rule of the project is: **a model that we only use (no training) still gets an evaluation script**, so we
know how well it works on *our* messages before the bot relies on it.

---

## 2. What the model is, and how it works inside

lid.176 is a **fastText classifier**. fastText is a very simple neural network, designed to be fast.

**Step 1: cut the text into pieces.** The message is cut into words **and** into small pieces of words
(character n-grams). For the word "voyage", fastText also uses pieces such as `<vo`, `voy`, `oya`, `yag`, `age`,
`ge>`. Pieces are very useful for languages: "-tion", "qu'", "ée" or "th" are strong clues even inside a word the
model never saw.

**Step 2: one vector per piece.** Every word and every piece has a learned vector (a short list of numbers). To save
memory, pieces are stored in a fixed number of slots using a hash function.

**Step 3: average.** All the vectors of the message are **averaged** into one single vector that represents the
whole message.

**Step 4: one linear layer + softmax.** This vector goes through one linear layer that gives a score for each of
the **176 languages**; softmax turns the scores into probabilities that add up to 1.

```
"Quel temps fait-il ?"
   → words + pieces: quel, temps, fait, <qu, que, uel, tem, emp, ...
   → one vector per piece → average → one vector
   → linear layer → softmax → fr 0.97, en 0.01, it 0.005, ...
```

So it is a neural network with **no hidden layer**: an average of embeddings followed by a linear classifier.
That is why it is so small and fast.

### How we read its answer

lid.176 answers among 176 languages, but our users only write English or French. We compared two ways of reading
its answer:

- **Reading A ("raw")**: take its top language. If it says Italian or Croatian, it is counted wrong.
- **Reading B ("en vs fr")**: look only at P(English) and P(French), and take the larger.

The bot uses **reading B**, with a confidence:

```
confidence = max(P(en), P(fr)) / (P(en) + P(fr))
```

Example: "demain" alone gets P(en) = 0.62, P(fr) = 0.27 → English, confidence 0.70 (not sure).

### How the bot uses it

The **first message** of a conversation sets the conversation language. After that, the language only changes if a
message is detected with **confidence ≥ 0.80**. So a short French "demain" (wrongly read as English, but not sure)
does not switch the conversation to English, while "sorry, can we speak English?" does.

---

## 3. Training

**We did not train it.** Facebook trained it with fastText's supervised mode:

- every training text came with its **language label** (supervised learning);
- prediction during training: average of the piece vectors → linear layer → probabilities over 176 languages;
- loss: **cross-entropy** (−log of the probability given to the right language);
- the piece vectors **and** the linear layer were updated by **gradient descent (SGD)**, so that pieces typical of
  a language end up pushing toward that language.

Because the model never saw our data, **for this model "train", "val" and "challenge" are all just test data**: we
can measure it on all of them. (We still did not use the **test** set: by the project's rule, it is kept untouched
for the final evaluation of the whole system.)

---

## 4. Evaluation

### 4.1 Method

Script: `src/lang_detect/evaluate.py`. It runs lid.176 on every message of four sets and compares with the true
language (`lang` field of the data):

| Set | Messages | What it tests |
|---|---|---|
| train | 2,107 | normal messages |
| val | 456 | normal messages |
| challenge | 40 | hard cases written by hand: no accents, city names only, mixed words |
| short messages | 40 | greetings and one-word replies ("ok", "merci", "demain") |

Measures: **accuracy** per set and per language, **precision / recall / F1** per language, the **confusion
matrix**, accuracy by message length and by lid.176's own confidence, and the list of every mistake.

### 4.2 Results

| Set | Reading A (raw) | **Reading B (en vs fr, used by the bot)** |
|---|---|---|
| train | 99.4 % | **99.8 %** |
| val | 99.8 % | **99.8 %** |
| challenge | 90.0 % | **95.0 %** |
| short messages | 85.0 % | **95.0 %** |
| train + val | 99.5 % | **99.8 %** |

Reading B is always better: when lid.176 hesitates, its top answer is sometimes Italian or Croatian (14 messages),
but English vs French is still right. That is why the bot uses reading B.

**Confusion matrix (train + val, reading B)** — rows = true language, columns = prediction:

| | predicted en | predicted fr |
|---|---|---|
| **true en** | 1,272 | 2 |
| **true fr** | 4 | 1,285 |

Precision, recall and F1 are all **99.7–99.8 %** for both languages: no language is favoured.

**By message length:** messages of 3–5 words: 95.1 %; 6 words or more: 99.9 %. The shorter the message, the
fewer clues.

**By lid.176's confidence:** when its confidence is below 0.50, it is right 88.9 % of the time; above 0.80 it is
right 100 % of the time. This justifies the **0.80 threshold** used by the bot to change the conversation language.

### 4.3 The mistakes (all of them, reading B)

| Message | True | Said |
|---|---|---|
| gbp to eur rate? | en | fr |
| taux dinars dirhams? | fr | en |
| Apple Pay marche a Kelibia ? | fr | en |
| Will it be sunny in Tozeur tomorrow? | en | fr |
| dossier visa Paris quels papiers | fr | en |
| cheap hotels sousse?? | en | fr |
| car rental sousse | en | fr |
| demain | fr | en |

They are all short, with few real words, often only place names or currency codes. This is exactly the case
handled by the bot's rule (the conversation language does not change on an unsure message).

---

## 5. Strengths, limits, and what to say to an examiner

**Strengths:** very accurate on normal messages (99.8 %), tiny, instant, no training needed, measured on our own
data.

**Limits:** very short messages (1–3 words) are less reliable (95 %). Handled by the conversation-language rule.

**Possible questions:**

- *Why not train your own?* With 3,000 messages we would learn our templates, not the languages. lid.176 learned
  from millions of sentences.
- *Why evaluate on train if it is pretrained?* Because it never saw our data, every set is new data for it.
- *Why reading B?* Our users only write English or French, so only those two probabilities matter. It fixes 14
  mistakes of reading A.

**Files:** `src/lang_detect/detect.py` (used by the bot), `src/lang_detect/evaluate.py` (evaluation),
`models/lang_detect/lid.176.ftz` (model), `eval/metrics/lang_detect_lid176.json` (final numbers),
`runs/lang_detect/2026-12-03_184046/` (full run: report, mistakes).
