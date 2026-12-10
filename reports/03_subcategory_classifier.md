# Report 3 — Subcategory classifier (MLP on TF-IDF)

**Module 3 of the project.** Once we know a message is about travel, the bot must know **what about**: a flight
price? a hotel? the weather? This model chooses one of **15 subcategories**; the category (one of 5) follows from
it.

| | |
|---|---|
| Model | **TF-IDF** features (words + pieces of words) → **MLP** neural network, 1 hidden layer of 64 neurons |
| Library | scikit-learn |
| Trained by us? | **Yes, from scratch**, on 1,784 travel messages, on the laptop (57 seconds) |
| Main result (val, 387 messages) | **91.5 %** accuracy, **91.6 %** macro F1, **95.9 %** for the category |

---

## 1. The task

| Category | Subcategories |
|---|---|
| flights | flight_search, flight_price, baggage |
| accommodation | hotel_search, hotel_price, hotel_facilities |
| local_transport | car_rental, transfer_taxi, public_transport |
| destination_info | weather, activities, visa_documents |
| budget_money | exchange_rate, trip_cost, payment_methods |

The classifier is **flat**: it chooses directly among the 15 subcategories, and the category is read from the
table. (A two-step model, category then subcategory, would add a second chance to be wrong.)

**Masking.** The model does not read the raw message but the **masked** one: places and dates are replaced by
`<LOC>` and `<DATE>` (found by the NER model, Report 4).

```
"combien coûte le billet pour Djerba vendredi ?"  →  "combien coûte le billet pour <LOC> <DATE> ?"
```

Why: the subject does not depend on the city. Without masking, the model could learn "Paris → flights" just
because many flight examples mention Paris. With masking it must learn the **intent words** ("billet",
"combien coûte").

---

## 2. What the model is, and how it works inside

The model has two parts.

### Part 1: TF-IDF turns text into numbers

A neural network needs numbers. **TF-IDF** gives each message a long vector with one column per "feature":

- **word features**: every word seen in training ("billet", "prix", "hotel", "piscine"...);
- **character-piece features**: every piece of 2 to 5 letters inside words ("pri", "prix", "ôtel"...). Pieces
  make the model robust to spelling mistakes and word forms ("hôtel", "hotels", "hotel" share pieces). A piece
  must appear in at least 2 training messages to be kept.

In total: **9,707 columns**. For each message, each column gets a weight:

- **TF (term frequency)**: how often the feature appears in this message (with a log scale, "sublinear", so a
  word repeated 3 times does not count 3 times more);
- **IDF (inverse document frequency)**: how **rare** the feature is in the training messages. A word in every
  message ("the", "le") gets a low weight; a rare, specific word ("bagage") gets a high weight.

Weight = TF × IDF. Most columns are 0 for a given message (it only contains a few words).

### Part 2: the MLP (multi-layer perceptron)

A small neural network:

```
9,707 TF-IDF numbers → hidden layer: 64 neurons (ReLU) → output layer: 15 neurons → softmax → 15 probabilities
```

- Each **hidden neuron** computes a weighted sum of all 9,707 inputs plus a bias, then **ReLU** (keep it if
  positive, else 0). Each neuron learns to detect a useful combination, for example "price words + flight
  words".
- Each **output neuron** (one per subcategory) computes a weighted sum of the 64 hidden values.
- **Softmax** turns the 15 scores into probabilities that add up to 1.

The model has about **622,000 weights** (9,707 × 64 + 64 × 15, plus biases).

The bot receives the best subcategory, its probability (the **confidence**), and the **top 2** with their
probabilities:

```
classify("combien coûte le billet pour <LOC> <DATE> ?")
→ flight_price, confidence 0.93, top2: flight_price 0.93, flight_search 0.05
```

The confidence matters: the Supervisor trusts the classifier on its own only when it is ≥ 60 % sure, and uses its
top 2 to check Mistral's reading.

---

## 3. Training

Script: `src/classifier/train.py`. Every setting is in `configs/classifier.yaml`. Seed 42 everywhere, so a new
run gives the same model.

**Data:** the 1,784 **travel** messages of the train set (non-travel messages are the filter's job), about 120 per
subcategory, balanced between English and French. Input = the normalized masked text (lowercase, clean
punctuation).

**Step 1: fit TF-IDF on train only.** The vocabulary and the IDF weights are computed from the training messages
only, then applied to val. (If val words were used, information from val would leak into the model.)

**Step 2: train the MLP, one epoch at a time.**

For each **mini-batch** of 32 messages:

1. **Prediction (forward pass):** each message goes through the network and gets 15 probabilities.
2. **Loss: cross-entropy** = −log(probability given to the correct subcategory). Confident and right → loss
   near 0; confident and wrong → large loss.
3. **Backpropagation** computes, for each of the ~622,000 weights, how the loss changes if that weight moves
   (the gradient), from the output layer back to the first layer.
4. **The Adam optimizer** moves every weight a small step against its gradient (learning rate 0.001). Adam adapts
   the step size of each weight from its recent gradients.
5. **L2 penalty (alpha = 0.001)** is added to the loss: it pushes weights toward small values, so the model cannot
   rely too much on any single word (less memorizing).

One pass over all 1,784 messages = one **epoch**.

**Step 3: early stopping.** After each epoch, the loss is measured on **val**. Training stops when the val loss has
not improved for 3 epochs, and the weights of the **best epoch** are kept. Here: **epoch 37** (val loss 0.337).

![learning curves](figures/classifier_learning_curves.png)

The curves show the classic picture: the train loss keeps going down to almost 0, while the val loss reaches a
minimum and then stops improving. After that point the model would only memorize the training messages.

**Choosing the settings (grid).** With `--grid`, the script trains several settings and compares them on val
(saving nothing):

| Hidden neurons | alpha | val accuracy | val macro F1 |
|---|---|---|---|
| 64 | 0.01 | 91.7 % | 91.8 % |
| **64** | **0.001** | **91.5 %** | **91.6 %** |
| 64 | 0.0001 | 90.7 % | 90.9 % |
| 256 | 0.0001 | 90.7 % | 90.8 % |
| 128 | 0.0001 | 90.2 % | 90.4 % |
| 32 | 0.0001 | 90.2 % | 90.4 % |

All settings are within 1.6 points: the size of the network matters little. We kept 64 neurons with alpha 0.001.
(0.01 was 0.2 points better but stopped at the epoch limit; the difference is within the noise of a 387-message
val set.)

---

## 4. Evaluation

### 4.1 Method

On the **val** set (387 travel messages the model never trained on): accuracy, **macro F1** (the average of the
F1 of each subcategory, so every subcategory counts equally), category accuracy, accuracy per language,
precision / recall / F1 per subcategory, confusion matrix, and the most frequent mistakes with an example.

The **test** set is not used: it is kept for the final evaluation.

### 4.2 Results

| | train | **val** |
|---|---|---|
| Accuracy (subcategory) | 100.0 % | **91.5 %** |
| Macro F1 | 100.0 % | **91.6 %** |
| Category accuracy | 100.0 % | **95.9 %** |
| English | 100.0 % | 89.5 % |
| French | 100.0 % | 93.4 % |

**Train 100 % vs val 91.5 %: a gap of 8.5 points.** The model knows its training messages perfectly (it partly
memorizes them) and gets about 1 new message in 12 wrong. Early stopping and the L2 penalty keep the gap from
growing. The training data comes partly from templates (similar sentences), which makes memorizing easy; val
contains new templates, so it is a fair test.

**Category accuracy (95.9 %) is higher than subcategory accuracy (91.5 %):** many mistakes stay inside the right
category (flight_price vs flight_search), which matters less for the bot (the same expert handles both).

### 4.3 Per subcategory (val)

| Subcategory | F1 | | Subcategory | F1 |
|---|---|---|---|---|
| baggage | 100.0 % | | hotel_search | 92.0 % |
| visa_documents | 100.0 % | | activities | 89.8 % |
| transfer_taxi | 98.0 % | | hotel_facilities | 88.5 % |
| exchange_rate | 98.0 % | | public_transport | 87.3 % |
| trip_cost | 96.3 % | | payment_methods | 87.0 % |
| hotel_price | 96.2 % | | flight_price | 76.6 % |
| weather | 96.0 % | | flight_search | 74.2 % |
| car_rental | 94.1 % | | | |

![confusion matrix](figures/classifier_confusion_matrix.png)

### 4.4 The main mistakes (33 in total)

| Count | True | Predicted | Example |
|---|---|---|---|
| 8 | flight_price | flight_search | "Any promotions on flights to Sidi Bou Said?" |
| 3 | flight_search | flight_price | "What's the next flight to Hammamet?" |
| 3 | activities | hotel_facilities | "Things to do in Nabeul with kids" |
| 3 | public_transport | flight_search | "Il y a un bac pour aller à Zarzis?" |
| 3 | payment_methods | public_transport | "Il faut prendre du liquide pour Mahdia" |

**The biggest confusion is flight_price ↔ flight_search** (11 of the 33 mistakes). These two are genuinely close:
"promotions on flights" is about price, but reads like a search. Even a human hesitates. In the bot this matters
little: both go to the same Flights expert and the same data tool, and the answer shows flights **with** their
prices.

---

## 5. Strengths, limits, and what to say to an examiner

**Strengths:** simple, fast (milliseconds), trained in a minute, 91.5 % on 15 classes, both languages, robust to
spelling thanks to character pieces, gives a usable confidence.

**Limits:** reads one message alone (no conversation), confuses close subcategories, memorizes the training set
(train 100 %).

**Possible questions:**

- *Why not a transformer?* The brief allowed it, but TF-IDF + MLP already reaches 91.5 %, trains in a minute on a
  laptop, and runs in milliseconds. The user chose one model per module.
- *Why is train 100 %?* With 622,000 weights and 1,784 messages, the network can memorize. What counts is val;
  early stopping picks the moment before val gets worse.
- *Why macro F1 and not only accuracy?* Macro F1 gives each subcategory the same importance, so a weak
  subcategory cannot hide behind the others.
- *Why is val "slightly optimistic"?* Val chose the best epoch and the settings. The test set, never used, will
  give the honest final number.

**Files:** `configs/classifier.yaml` (settings), `src/classifier/train.py` (training), `src/classifier/classify.py`
(used by the bot), `models/classifier/mlp_tfidf.joblib` (saved model: TF-IDF + MLP), `eval/metrics/classifier_mlp_tfidf.json`
(final numbers), `runs/classifier/2026-12-03_193310/` (full run: log, curves, confusion matrix, report),
`runs/classifier/2026-12-03_191438/` (the settings comparison).
