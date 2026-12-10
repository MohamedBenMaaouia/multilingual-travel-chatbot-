# Report 4 — Named entity recognition (XLM-RoBERTa + rules)

**Module 4 of the project.** To answer "a flight from Tunis to Djerba the day after tomorrow", the bot needs the
**places** (Tunis, Djerba) and the **date** (2026-11-27). This module finds them in two steps: a fine-tuned
transformer finds **where** they are in the text, then rules say **what they mean**.

| | |
|---|---|
| Model | **XLM-RoBERTa base** (277 million weights), fine-tuned for token classification |
| Labels | `LOC` (places) and `DATE` (dates), in the BIO scheme |
| Trained by us? | **Yes, fine-tuned** on Google Colab (free T4 GPU), from a pretrained model |
| Main result | entity F1 **99.2 %** on val, **92.4 %** on a challenge set of places and dates never seen |
| Second step | rules: canonical names, real dates, origin / destination, amounts, people, airlines |

---

## 1. The task: one label per word

NER (named entity recognition) is a **token classification** task: every word gets a label. We use the **BIO**
scheme:

| Label | Meaning |
|---|---|
| `B-LOC` | first word of a place |
| `I-LOC` | following word of the same place |
| `B-DATE` | first word of a date |
| `I-DATE` | following word of the same date |
| `O` | not an entity |

```
vol    de  La     Marsa  à  Tunis  après-demain
O      O   B-LOC  I-LOC  O  B-LOC  B-DATE
```

B and I are needed to separate two entities that follow each other ("Tunis Djerba" = two places, "La Marsa" =
one place).

---

## 2. What the model is, and how it works inside

### XLM-RoBERTa (pretrained by Facebook)

**XLM-RoBERTa base** is an **encoder transformer** (the BERT family):

- a **tokenizer** cuts the text into **sub-word pieces** from a vocabulary of 250,000 pieces shared by 100
  languages: "Kerkennah" may become `▁Ker` + `ken` + `nah`. So no word is ever unknown;
- each piece becomes a vector of 768 numbers, plus information about its position;
- **12 transformer layers**. In each, **self-attention** lets every piece look at **all the other pieces, to the
  left and to the right**, and mix in the information it needs. That is how "Paris" learns from its neighbours
  whether it is a destination ("to Paris") and how "Saturday" is recognised as part of a date;
- at the end, every piece has a vector that describes it **in its context**.

It was **pretrained by Facebook** on 2.5 TB of web text in 100 languages, with a self-supervised task called
**masked language modelling**: hide 15 % of the pieces of a sentence and predict them from the others. No human
labels are needed (the answer is the hidden word). This is how it learned the structure of English and French.

### What we added

A small **classification layer** on top: for each piece, a linear layer turns its 768-number vector into **5
scores** (one per BIO label), and softmax turns them into probabilities. This layer starts random; the whole model
is then fine-tuned.

### From pieces back to words

A word cut into several pieces gets the label of its **first piece** (the other pieces are ignored), so the output
is one label per word. Then consecutive `B-`/`I-` words are joined into entities with their position in the text:

```
"flight from tunis to Paris tomorrow"
→ tunis (LOC, characters 12–17), Paris (LOC, 21–26), tomorrow (DATE, 27–35)
```

The **same word-splitting code** (`src/ner/words.py`) is used for training and for the bot, so the model sees at
run time exactly what it learned from.

### Step 2: the rules give the meaning

The model only says **where** the entities are. `src/ner/rules.py` turns them into values the data tools can use:

| What | Example |
|---|---|
| canonical place, using lexicons and fuzzy matching | "jerba", "Djerba", "djerbaa" → `Djerba` |
| kind of place | city, country or region |
| role | "from Tunis" → origin, "to Paris" → destination, otherwise location |
| date → real date, from today | "après-demain" → 2026-11-27; "next friday", "le 20 décembre" |
| amounts and currencies | "200 euros", "50 dt" |
| counts | "3 nuits", "on est 4" |
| airlines | "Tunisair" |
| doubtful spelling | score between 0.80 and 0.85 → the bot asks which place was meant |

Some cases are **not guessed on purpose**: Ramadan or Eid dates (the bot asks), slang ("tmrw"). Missing
information is asked, never invented.

---

## 3. Training (fine-tuning)

Script: `src/ner/train.py`, settings in `configs/ner.yaml`, seed 42. It runs on Google Colab (our laptop's 4 GB GPU
is too weak) through the notebook `notebooks/04_ner_colab_launcher.ipynb`, which only clones the repository, runs
the script and downloads the result into `models/ner_xlmr/`.

**Data:** **all** 2,107 training messages, travel and non-travel (non-travel messages teach "no entity here"),
with 1,742 places and 392 dates. The **original** text is used (not lowercased): capital letters are a clue for
place names. The labels are exact because the data generator inserted the entities itself and recorded their
positions (see the dataset report). The script stops if an entity does not start and end on word boundaries.

**Preparing the labels:** each word gets its BIO label; then the words are cut into pieces. The **first piece** of a
word gets the word's label; the other pieces and the special tokens get **−100**, which means "ignore in the
loss".

**The training loop (Hugging Face Trainer):**

1. **Prediction:** a batch of 16 messages goes through the 12 layers and the classification layer; every piece
   gets 5 probabilities.
2. **Loss:** cross-entropy between the predicted and the true label of each first piece.
3. **Backpropagation** computes the gradient of **all 277 million weights** (the pretrained ones too: they are
   adjusted, not frozen).
4. **AdamW** updates the weights. Settings chosen for a pretrained model:
   - **learning rate 3e-5**, about 30 times smaller than the classifier's: big steps would erase what the
     pretrained model knows;
   - **warmup**: the learning rate rises from 0 during the first 10 % of the steps, then decreases linearly;
   - **weight decay 0.01**: a penalty on large weights;
   - **fp16**: 16-bit calculations, about 2 times faster on the GPU.
5. **5 epochs.** After each epoch: train loss, val loss and **val entity F1**. The epoch with the **best val F1**
   is kept.

| Epoch | Train loss | Val loss | Val entity F1 |
|---|---|---|---|
| 1 | 0.5936 | 0.0306 | 88.8 % |
| 2 | 0.0163 | 0.0083 | 98.8 % |
| 3 | 0.0070 | 0.0049 | 98.9 % |
| **4 (kept)** | 0.0034 | 0.0052 | **99.2 %** |
| 5 | 0.0023 | 0.0043 | 98.9 % |

![learning curves](figures/ner_learning_curves.png)

After **one** epoch the model is already at 88.8 %, and at 98.8 % after two: this is the power of pretraining.
The model already understands the language; it only has to learn our 5 labels.

---

## 4. Evaluation

### 4.1 Method

The script evaluates with the **same function the bot uses**, word by word. Measure: **entity-level** precision,
recall and F1 with **seqeval**. An entity counts as correct only if **its label and both its boundaries** are
exactly right: "La Marsa" found as "Marsa" is a mistake.

| Set | Messages | Places | Dates | Purpose |
|---|---|---|---|---|
| train | 2,107 | 1,742 | 392 | fit check |
| val | 456 | 364 | 78 | chooses the epoch + main result |
| **challenge** | 40 | 46 | 28 | places and dates **outside our lexicons**: the honest test |

Why a challenge set: train, val and test only contain places and dates from our lexicons (the generator used
them). A model could score well just by recognising those names. The challenge set uses places and dates the model
never saw (Beja, Sbeitla, "tomorrow morning", misspellings), to measure if it really generalises.

### 4.2 Results

| Set | Precision | Recall | **Entity F1** | LOC F1 | DATE F1 | English | French |
|---|---|---|---|---|---|---|---|
| train | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 99.9 % | 100.0 % | 100.0 % |
| **val** | 98.9 % | 99.5 % | **99.2 %** | 99.6 % | 97.5 % | 98.6 % | 99.8 % |
| **challenge** | 94.4 % | 90.5 % | **92.4 %** | 94.5 % | 88.9 % | 90.4 % | 94.4 % |

- **Train 100 % vs val 99.2 %**: a gap of only 0.7 points, so no real overfitting.
- **Val 99.2 %**: only 5 of 456 messages have a mistake.
- **Challenge 92.4 %**: lower, as expected, but good for places and dates it never saw. This is the number to
  remember for real use.
- The model was checked again on the laptop after download (`--evaluate`): identical numbers.

### 4.3 The mistakes

| Message | Truth | Model |
|---|---|---|
| flight Nabeul Zarzis today | Nabeul + Zarzis (2 places) | "Nabeul Zarzis" (1 place) |
| Are exchange offices in Paris open on Sundays? | Paris | Paris + "Sundays" as a date |
| Train from Tunis to Beja **tomorrow morning** | date = "tomorrow morning" | date = "tomorrow" |
| vol **djrba** paris dmain | djrba = a place | missed "djrba" |
| Que faire à Sbeitla pendant le **Ramadan** ? | Ramadan = a date | missed |

Two kinds of mistakes: **places side by side** ("Nabeul Zarzis") and **unusual dates or misspellings**. The first
kind is fixed by a rule, `split_two_places()`: when one "place" is in fact two known places, it is cut in two.
With this rule, the places are right in **325 of 325** val messages that contain places.

---

## 5. Strengths, limits, and what to say to an examiner

**Strengths:** 99.2 % on val, 92.4 % on unseen entities, works in both languages, robust to unknown words
(sub-word pieces), exact boundaries; the rules turn text into values the bot can use.

**Limits:** the heaviest of our models (560 MB); abbreviations and slang ("tmrw", "dmain")
and some multi-word dates are missed; needs a GPU to train.

**Possible questions:**

- *Why fine-tune instead of training from scratch?* 2,107 messages are far too few to learn a language from
  zero. The pretrained model already knows English and French; fine-tuning only teaches our 5 labels. It reached
  88.8 % after one epoch.
- *Why such a small learning rate?* Big steps would destroy the pretrained knowledge ("catastrophic
  forgetting").
- *Why only the first piece of each word?* So each word is counted once in the loss and predicted once.
- *Why seqeval, entity-level?* A word-level score would give credit for half an entity. For the bot, "La" alone
  is useless: only the full, exact entity counts.
- *Why also rules?* The model finds the words; the bot needs values (a canonical city, an ISO date, origin or
  destination). Rules do that exactly and explainably.

**Files:** `configs/ner.yaml` (settings), `src/ner/train.py` (training + `--evaluate`), `src/ner/words.py` (word
splitting, shared), `notebooks/04_ner_colab_launcher.ipynb` (Colab launcher), `src/ner/extract.py` (used by the
bot), `src/ner/rules.py` + `data/lexicons/` (the meaning), `models/ner_xlmr/` (model, 560 MB),
`data/challenge/ner_challenge.jsonl`, `eval/metrics/ner_xlmr.json` (final numbers), `runs/ner/` (training run and
the re-check on the PC).
