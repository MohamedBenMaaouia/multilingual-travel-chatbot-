# Project reports — Multilingual travel agency chatbot (English / French)

These reports explain what was built, how each part works, how the models were trained and how everything was
evaluated. They are written to be read without looking at the code.

## The project in one paragraph

A chatbot for a travel agency that sells trips to and from Tunisia. The user writes in **English or French**; the
bot answers in the same language about flights, hotels, local transport, the destination (weather, activities,
visas) and money (exchange, trip cost, payment). It runs **entirely on a laptop**: four AI models read the message,
a **LangGraph** workflow decides what to do and remembers the conversation, the facts come from our own **mock
travel data**, and a local language model (**Mistral 7B**, through Ollama) writes the answer, checked by code.

## How the parts fit together

```
User message
   │
   ├─ Report 1  Language detection (lid.176) ............ which language?
   ├─ Report 4  NER (XLM-RoBERTa) + rules ................ which places, dates, amounts?
   ├─ Report 3  Subcategory classifier (MLP on TF-IDF) ... which subject?
   └─ Report 2  Mistral understanding call ............... travel or not? what is the user doing?
   │
   ▼
Report 5  LangGraph workflow: the Supervisor decides → experts call the data tools (Report 7)
          → Mistral writes the answer, code checks it
   │
   ▼
Report 8  The application (API + chat page) and the tests
Report 6  The dataset every model was trained and evaluated on
```

## The reports

| # | Report | What it covers |
|---|---|---|
| 1 | [Language detection (lid.176)](01_language_detection.md) | pretrained fastText model, evaluated on our data |
| 2 | [Travel filter / understanding call (Mistral)](02_travel_filter_mistral.md) | prompting a local LLM as a classifier; v1 / v3 / v4 |
| 3 | [Subcategory classifier (MLP on TF-IDF)](03_subcategory_classifier.md) | trained from scratch; 15 subcategories |
| 4 | [NER (XLM-RoBERTa + rules)](04_ner_xlmr.md) | fine-tuned transformer for places and dates |
| 5 | [The LangGraph workflow](05_langgraph_workflow.md) | how the models are combined into an agentic chatbot |
| 6 | [The dataset](06_dataset.md) | how the 3,013 messages were generated, labelled and split |
| 7 | [The travel data and tools](07_mock_travel_data.md) | the mock API: weather, hotels, flights, rates, visas |
| 8 | [The application and the tests](08_app_and_tests.md) | FastAPI + Streamlit, feedback, 292 + 9 tests |

**Suggested reading order:** this page → Report 5 (the big picture) → Reports 1–4 (the models) → Report 6 (the
data) → Reports 7 and 8.

## Main results

| Part | Measure | Result |
|---|---|---|
| Language detection | accuracy, train + val (2,563 messages) | **99.8 %** (95 % on hard and very short messages) |
| Travel filter (Mistral, v4) | accuracy / F1 "not travel", val | **97.8 %** / **93.1 %**, 8 of 387 travel messages refused |
| Subcategory classifier | accuracy / macro F1, val (15 classes) | **91.5 %** / **91.6 %** (category: 95.9 %) |
| NER | entity F1, val / unseen places and dates | **99.2 %** / **92.4 %** |
| Whole chatbot | messages handled correctly, development / held-out conversations | **97.5 %** / **100 %** (previous design: 66.2 %) |

The **test set** (450 messages) has not been used yet: it is kept for the final evaluation.

## Choices made in this project (differences from the original brief)

| Brief | What we did | Why |
|---|---|---|
| One-Class SVM for the travel filter | the local LLM (Mistral) with a prompt | "not travel" is unlimited; the LLM understands meaning, not just words |
| Compare at least 2 models per module | **one model per module** | decided by the project owner; each model is compared with a baseline or earlier version instead (v1 → v3 → v4 prompts, settings grid, previous workflow) |
| Real APIs (weather, flights...) | **mock data** with API-shaped functions | project rule: no external APIs; reproducible results |
| Answer in under 2 seconds | 10–40 s, **streamed** | not reachable with a 7B model on a 4 GB GPU; the user sees the words as they come |

## Hardware

Windows laptop, RTX 2050 GPU with 4 GB of memory. The NER model was fine-tuned on Google Colab (free T4 GPU); every
other model and the whole chatbot run locally.

**Figures** used by the reports are in `figures/` (copies of the training runs' figures).
