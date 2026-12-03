"""Module 4 - NER (places and dates) with the fine-tuned XLM-RoBERTa model, as used by the chatbot.

    from src.ner.extract import extract_entities
    extract_entities("flight from tunis to Paris tomorrow")
    -> [{"text": "tunis", "label": "LOC", "start": 12, "end": 17},
        {"text": "Paris", "label": "LOC", "start": 21, "end": 26},
        {"text": "tomorrow", "label": "DATE", "start": 27, "end": 35}]

The model is trained by src/ner/train.py (settings in configs/ner.yaml) on Google Colab, launched by
notebooks/04_ner_colab_launcher.ipynb, and unzipped into models/ner_xlmr/ (not stored in git).
It works on the ORIGINAL text (not lowercased: XLM-R is case-sensitive).
The word splitting and the tag-to-span logic come from src/ner/words.py, the same code the training uses.
"""

from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.ner.words import split_words, tags_to_spans

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "ner_xlmr"
MAX_LENGTH = 96                            # tokens; our messages are far shorter (same value as training)


@lru_cache(maxsize=1)          # load once (a few seconds), then reuse
def _load():
    if not MODEL_DIR.exists():
        raise FileNotFoundError(f"{MODEL_DIR} not found. Train it on Colab with notebooks/04_ner_colab_launcher.ipynb "
                                "and unzip the downloaded zip into the project (models/ner_xlmr/).")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR, dtype=torch.float32)  # saved in fp16
    model.eval()
    return tokenizer, model


def predict_word_tags(tokenizer, model, words, max_length=MAX_LENGTH):
    """One BIO tag per word = the model's tag for the word's FIRST sub-token (as in training).
    Also used by src/ner/train.py to evaluate, so the reported numbers measure exactly what the bot does."""
    enc = tokenizer(words, is_split_into_words=True, truncation=True, max_length=max_length,
                    return_tensors="pt").to(model.device)
    with torch.no_grad():
        pred = model(**enc).logits.argmax(-1)[0].tolist()
    tags, previous = ["O"] * len(words), None
    for pos, wid in enumerate(enc.word_ids()):
        if wid is not None and wid != previous:
            tags[wid] = model.config.id2label[pred[pos]]
        previous = wid
    return tags


def extract_entities(text: str) -> list[dict]:
    tokenizer, model = _load()
    words = split_words(text)
    if not words:
        return []
    tags = predict_word_tags(tokenizer, model, [w for w, _, _ in words])
    return tags_to_spans(text, words, tags)


if __name__ == "__main__":                 # quick manual check:  python -m src.ner.extract
    import time
    for msg in ["flight from tunis to Paris tomorrow", "Quel temps fait-il à La Marsa le 20 décembre ?",
                "flight from Tunis to Kerkennah next Friday", "combien vaut l'euro en dinars ?",
                "un louage de kasserine à sousse après-demain ?"]:
        start = time.perf_counter()
        ents = extract_entities(msg)
        print(f"{(time.perf_counter() - start) * 1000:6.0f} ms | {msg}\n          -> {[(e['text'], e['label']) for e in ents]}")
