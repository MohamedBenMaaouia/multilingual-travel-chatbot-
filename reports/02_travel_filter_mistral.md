# Report 2 — Travel filter / Conversation Understanding call (Mistral 7B)

**Module 2 of the project.** The bot must recognise messages that are **not about travel** ("give me a couscous
recipe", "hello") so it does not try to answer them as travel questions. In the final version, this job is done by
a wider call to the local language model, which also says **what the user is doing in the conversation**.

| | |
|---|---|
| Model | **Mistral 7B Instruct**, run locally with **Ollama** (`mistral:7b-instruct`, 4.4 GB) |
| Trained by us? | **No.** It is used with a **prompt** (instructions + solved examples). The prompt is evaluated like a model. |
| Version used by the bot | **v4**, the Conversation Understanding call |
| Main result (val, 456 messages) | **97.8 %** accuracy, **F1 93.1 %** on "not travel", only **8** travel messages refused |
| Decision of the user | an LLM instead of the **One-Class SVM** proposed by the brief |

---

## 1. Why an LLM instead of a One-Class SVM

The brief proposed a **One-Class SVM**: learn a boundary around travel messages only, and call anything outside it
"not travel". We chose the LLM instead because:

- "not travel" is unlimited (cooking, sport, school...). A model that only saw travel messages must decide on
  things it has never seen; the LLM already knows what cooking or football is.
- A city name does not make a message travel: "a recipe from Sfax" is not travel. Word-based models are fooled by
  the city; the LLM reads the meaning.
- Mistral is already used by the bot to write answers, so it costs no extra model.

The price: an LLM call is slow (about 1.5–6 s on this laptop) compared with a small classifier.

---

## 2. What the model is, and how it works inside

**Mistral 7B** is a **decoder transformer** (the same family as GPT), with about **7 billion weights**:

- the text is cut into **tokens** (pieces of words; vocabulary of about 32,000 tokens), each turned into a vector;
- **32 transformer layers**. In each, **self-attention** lets every token look at the previous tokens and decide
  which ones matter (for "the bank of the river", "bank" looks at "river"); then a small neural network
  transforms each token;
- the last layer gives, for the next position, a probability for **each token of the vocabulary**. The model writes
  one token, adds it to the text, and predicts the next one, and so on.

Ollama stores the weights in a compressed form (about 4 bits per weight instead of 16), which is why 7 billion
weights fit in 4.4 GB. Our GPU has only 4 GB, so part of the model runs on the processor: it writes about
**9 tokens per second**.

### How Mistral was trained (by its makers, not by us)

1. **Pretraining (self-supervised):** on a huge amount of text, predict the **next token** at every position. The
   answer is always the real next word of the text, so no human labels are needed. Loss = cross-entropy;
   weights updated by backpropagation and the AdamW optimizer.
2. **Instruction tuning (supervised):** more training on examples "instruction → good answer". This is what the
   **"Instruct"** in the name means: it follows instructions.

### How we use it: prompting

We do **not** change its weights. We write a **prompt** that turns it into a classifier:

- **instructions**: the 15 travel subjects and the 9 kinds of message, each defined in one line;
- **11 solved examples** (few-shot), written by hand in English and French, one or two per kind. None of them
  comes from the train, val, test or conversation sets, so the evaluation is fair;
- the **input**: the memory of the conversation, the bot's last message, what NER + rules found, and the new
  message.

Two settings make the answer reliable:

- **Temperature 0**: Mistral always picks its most likely token, so the same input always gives the same output.
- **A forced JSON format**: Ollama only allows Mistral to write text that matches a fixed schema, here
  `{"kind": ..., "subject": ...}` with only the allowed values. It cannot answer with a sentence.

Example:

```
Memory: subject weather · known: place=Sfax · last results: weather in Sfax
Bot's last message: In Sfax tomorrow...
Found in the message: places: Sfax
New message: give me a recipe from sfax
→ {"kind": "off_topic", "subject": "none"}
```

The **9 kinds**: new_request, answer, follow_up, correction, refine, two_requests, small_talk, off_topic, unclear.
For the travel filter, **small_talk and off_topic mean "not travel"**, all the others mean "travel".

---

## 3. The versions (how the prompt was developed)

Because the model is not trained, **improving it means improving the prompt**, and each version is measured.

| Version | Prompt | Answer |
|---|---|---|
| **v1** | zero-shot: a short instruction, no examples (the baseline) | one word, TRAVEL or OTHER |
| **v3** | strict definition of travel + "greetings and thanks are OTHER" + **16 solved examples taken from train** | forced JSON `{"label": "TRAVEL" or "OTHER"}` |
| **v4** (used now) | the Conversation Understanding call described above: 9 kinds, 11 examples, sees the conversation | forced JSON `{"kind", "subject"}` |

A rule common to all versions: **if the answer is unclear, the message counts as travel**, because refusing a real
customer is the worst error.

v4 replaced v3 because v3 judged each message **alone**: "demain" or "and in Sousse?" mean nothing without the
conversation. v4 answers the same question (travel or not) **and** what the user is doing, in one call.

---

## 4. Training

There is **no training** of weights: the "learning" is in the prompt.

- The few-shot examples of v3 were **taken from the train set** only, never from val or test (the project's rule:
  anything that learns from data uses train only).
- The 11 examples of v4 were **written by hand**; a test (`tests/test_interpreter.py`) checks that none of them
  appears in val, test, the challenge set or the conversation sets.
- The model sees the examples as previous turns of the conversation and imitates their format and their logic.
  This is called **in-context learning**: the model "learns" from the prompt without changing any weight.

---

## 5. Evaluation

### 5.1 Method

Script: `src/travel_filter/evaluate.py`, settings in `configs/travel_filter.yaml`. Every message is sent **alone**
(no conversation) and the answer is compared with the true label (`is_travel`).

| Set | Messages | Content |
|---|---|---|
| val | 456 | 387 travel, 69 not travel |
| challenge | 40 | 20 travel, 20 not travel, written by hand to be tricky ("a recipe from Sfax", "hello", short travel questions) |

Because **"not travel" is the class we want to detect**, the measures are:

- **precision (not travel)**: of the messages refused, how many really were not travel;
- **recall (not travel)**: of the non-travel messages, how many were caught;
- **F1**: the balance of the two;
- **false rejection rate**: the share of real travel messages that were refused, **the worst error**, because a
  real customer gets no answer.

### 5.2 Results on val

| | v1 (baseline) | v3 (old filter) | **v4 (used now)** |
|---|---|---|---|
| Accuracy | 78.7 % | 96.5 % | **97.8 %** |
| Precision (not travel) | 40.5 % | 81.9 % | **89.3 %** |
| Recall (not travel) | 87.0 % | 98.6 % | **97.1 %** |
| **F1 (not travel)** | 55.3 % | 89.5 % | **93.1 %** |
| **Travel messages refused** | 88 (22.7 %) | 15 (3.9 %) | **8 (2.1 %)** |
| Not-travel let through | 9 | 1 | 2 |
| Unclear answers | 15 | 0 | 0 |
| English / French accuracy | 72.4 / 84.8 % | 96.9 / 96.1 % | 97.3 / 98.3 % |
| Challenge set (40) | 30 / 40 | 40 / 40 | **40 / 40** |
| Time per message | 0.8 s | 1.5 s | 5.8 s * |

\* v4 was measured while another program used the graphics card, so Mistral ran almost entirely on the processor.
v4's prompt is longer (it includes the conversation), so it is slower, but not as much as this number suggests.

**What the numbers say:**

- The baseline v1 refused almost **1 travel message in 4**: without examples, Mistral calls many travel questions
  "OTHER". The examples and the strict definition (v3) fixed most of it.
- v4 halves the refused travel messages compared with v3 (15 → 8), with almost the same number of non-travel
  messages let through (1 → 2).

**Confusion matrix of v4 on val:**

| | predicted travel | predicted not travel |
|---|---|---|
| **really travel** | 379 | 8 |
| **really not travel** | 2 | 67 |

### 5.3 The remaining mistakes of v4

- **8 travel refused:** mostly payment questions about the agency itself ("which payment methods do you
  accept?", "what happens if my online payment is declined?"), plus "room service at the hotel?", two weather
  messages and "vegetarian menus at the restaurant?".
- **2 not-travel accepted:** "suggest activities to do with children on a rainy afternoon" (sounds like
  travel) and a question about appliance warranties.

### 5.4 Inside the bot: a safety check by the classifier

In the bot, Mistral's reading is **checked** by the Supervisor (see the workflow report): if Mistral says
"off-topic" but the subcategory classifier is **at least 95 % sure** it is a travel subject, the message is treated
as travel. The 95 % threshold was chosen on the **train** set (only 1.2 % of non-travel train messages reach it).
Re-applying this check to the val answers above: **only 1 travel message is still refused**, and 4 non-travel
messages get through (accuracy about 98.9 %). We accept this trade-off because refusing a customer is worse than
answering "I found nothing" to an off-topic question.

---

## 6. Strengths, limits, and what to say to an examiner

**Strengths:** understands meaning, not words; works in both languages; sees the conversation; never invents a
format (forced JSON); measured against a baseline.

**Limits:** slow on this laptop; the model can still misread (which is why the Supervisor checks it); questions
about paying the agency itself are sometimes refused.

**Possible questions:**

- *You did not train anything: is it really a model evaluation?* Yes: the prompt is the "model". It is measured
  on held-out data exactly like a trained classifier, with a baseline (v1) to show what the prompt adds.
- *Why temperature 0?* Reproducibility: the same message always gets the same answer, so the numbers can be
  regenerated.
- *Why is a refused travel message worse than an accepted off-topic one?* A refused customer gets nothing; an
  off-topic message that slips through only gets an "I found nothing" answer.
- *Why not fine-tune Mistral?* Fine-tuning 7 billion weights needs far more GPU memory than our 4 GB, and the
  prompt already reaches 97.8 %.

**Files:** `src/pipeline/interpreter.py` (v4 prompt and examples), `src/travel_filter/llm_filter.py` (v1, v3, and
the v4 entry point), `src/llm/ollama_client.py` (talks to Ollama), `src/travel_filter/evaluate.py` +
`configs/travel_filter.yaml` (evaluation), `data/challenge/travel_filter_challenge.jsonl`,
`eval/metrics/travel_filter_llm.json` (final numbers of v1, v3, v4), `runs/travel_filter/` (one folder per
version, with every answer of Mistral).
