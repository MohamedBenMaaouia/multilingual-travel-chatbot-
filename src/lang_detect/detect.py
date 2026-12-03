"""Module 1 - Language detection, as used by the chatbot.

    from src.lang_detect.detect import detect_language
    detect_language("Quel temps fait-il à Djerba demain ?")   ->  ("fr", 0.99...)

Model: Facebook's pretrained language identifier lid.176 (no training on our data). It scores 176 languages;
our users only write English or French, so we compare only P(en) and P(fr) ("reading B" in
src/lang_detect/evaluate.py: 99.8% on train + val, 95% on the challenge and short-message sets).

Returns the language and a confidence c = max(P(en), P(fr)) / (P(en) + P(fr)), between 0.5 and 1.
What to do when c is low (keep the conversation's language) is the Supervisor's job, not this function's.
"""

from functools import lru_cache

from src.lang_detect.evaluate import load_model, predict

_load_model = lru_cache(maxsize=1)(load_model)      # load the model the first time only, then reuse it


def detect_language(text: str) -> tuple[str | None, float]:
    """Return (language, confidence). An empty message returns (None, 0.0)."""
    if not text or not text.strip():
        return None, 0.0
    p = predict(_load_model(), text.strip())
    p_en, p_fr = p["p_en"], p["p_fr"]
    lang = "en" if p_en >= p_fr else "fr"
    confidence = max(p_en, p_fr) / (p_en + p_fr) if p_en + p_fr > 0 else 0.5
    return lang, confidence


if __name__ == "__main__":                 # quick manual check:  python -m src.lang_detect.detect
    for msg in ["Quel temps fait-il à Djerba demain ?", "What's the weather in Djerba tomorrow?",
                "hello", "bonjour", "demain", "paris ?", "   "]:
        print(f"{msg!r:45} -> {detect_language(msg)}")
