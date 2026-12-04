"""Module 2 - Travel filter using the local LLM (decided by the user instead of a One-Class SVM).

    from src.travel_filter.llm_filter import classify_travel
    classify_travel("how much is a ticket to paris?")   ->  {"is_travel": True, "raw": '{"label": "TRAVEL"}', ...}

The LLM labels the message TRAVEL or OTHER. If its answer is unclear we treat the message as travel:
refusing a real customer (false rejection) is the worst mistake for the chatbot.

Prompt versions (all measured by src/travel_filter/evaluate.py, so the report can compare them):
  v1 - zero-shot baseline: a short instruction only, the model answers one word.
  v3 - used by the chatbot (src/pipeline/understanding.py):
         - a stricter definition of TRAVEL and OTHER,
         - "greetings, thanks and acknowledgements are OTHER",
         - 16 solved examples taken from the TRAIN set (few-shot), English and French,
         - the answer is FORCED to be {"label": "TRAVEL"} or {"label": "OTHER"} by a JSON schema (no unclear answers).
  v4 - used by the chatbot since the Conversation Understanding call (src/pipeline/interpreter.py) replaced the
       filter call: Mistral says what KIND of message it is (new request, follow-up... small talk, off-topic);
       small_talk and off_topic = OTHER. Here it sees the message ALONE (empty memory) + what NER + rules found in
       it, so v3 and v4 are compared on the same single messages.
  (v2 = v3 without the greetings sentence; it was a step toward v3 and is no longer kept.)
"""

import json

from src.llm.ollama_client import chat

DEFAULT_MODEL = "mistral:7b-instruct"   # the project's single LLM for every LLM task
VERSIONS = (1, 3, 4)

PROMPT_V1 = (
    "You are a classifier for a travel agency chatbot. Decide whether the user's message is about travel: "
    "flights, hotels and accommodation, local transport (taxis, car rental, trains, buses, louages), "
    "weather at a destination, things to do at a destination, visas and travel documents, currency exchange, "
    "trip budget, or how to pay for a trip. "
    "Messages are written in English or French. "
    "Answer with exactly one word: TRAVEL or OTHER."
)

PROMPT_V3 = (
    "You are a strict classifier for a travel agency chatbot. Label the user's message TRAVEL or OTHER.\n"
    "TRAVEL = anything a travel agency would answer: flights and airlines, luggage and baggage rules, hotels and "
    "their services, local transport (taxis, car rental, trains, buses, louages), the weather or temperature in a "
    "city, things to do at a destination, visas, passports and vaccines for a trip, currency exchange and "
    "converting amounts of money, trip costs and budgets, and how to pay (cards, cash, bank transfer).\n"
    "OTHER = everything else: cooking, health, school, work, technology, sport, pets, home, music, films, writing "
    "messages, general knowledge, greetings, even when the message mentions a city.\n"
    "Greetings, thanks, goodbyes and short acknowledgements ('ok', 'merci', 'perfect') are OTHER: "
    "they are not a travel request.\n"
    "Messages are in English or French.\n"
    "Reply with one word only: TRAVEL or OTHER. Never write anything else."
)

# Solved examples for v3, all taken from data/processed/train.jsonl (never from val or test; checked by the tests).
FEW_SHOT = [
    ("What's the value of 100 Swiss francs in Tunisian dinars?", "TRAVEL"),
    ("My soup is too salty. How can I fix it?", "OTHER"),
    ("Combien valent 120 euros en francs suisses ?", "TRAVEL"),
    ("Quel est le sport le plus suivi à Djerba ?", "OTHER"),
    ("Quel temps fera-t-il à Tunis demain ?", "TRAVEL"),
    ("Comment transférer mes photos vers un nouvel ordinateur ?", "OTHER"),
    ("Can I put perfume bottles in my checked suitcase?", "TRAVEL"),
    ("Tu peux me donner une recette simple de gratin de pommes de terre ?", "OTHER"),
    ("Combien de kilos de bagages en soute sont autorisés ?", "TRAVEL"),
    ("Hey, are you there?", "OTHER"),
    ("Puis-je payer mon hôtel à Tunis avec une carte bancaire étrangère ?", "TRAVEL"),
    ("What is the population of Sfax?", "OTHER"),
    ("Do you accept cash payments for hotel reservations?", "TRAVEL"),
    ("Can stress cause stomach discomfort?", "OTHER"),
    ("Is there a children's swimming pool at the resort in Zarzis?", "TRAVEL"),
    ("I have 300 pounds left. How much is that in Tunisian dinars?", "TRAVEL"),
]

# v3 output format: Ollama only lets the model write JSON matching this schema
LABEL_SCHEMA = {"type": "object", "properties": {"label": {"type": "string", "enum": ["TRAVEL", "OTHER"]}},
                "required": ["label"]}


def build_messages(text, version=3):
    """v1: instruction + message. v3: instruction + the 16 examples as previous turns + message."""
    if version not in VERSIONS:
        raise ValueError(f"unknown prompt version {version}; available: {VERSIONS}")
    if version == 1:
        return [{"role": "system", "content": PROMPT_V1}, {"role": "user", "content": text}]
    messages = [{"role": "system", "content": PROMPT_V3}]
    for example, label in FEW_SHOT:
        messages += [{"role": "user", "content": example},
                     {"role": "assistant", "content": json.dumps({"label": label})}]
    return messages + [{"role": "user", "content": text}]


def read_label(raw, version):
    """The model's answer -> "TRAVEL", "OTHER" or "" (unclear)."""
    if version == 1:
        answer = raw.strip().upper()
    else:
        try:
            answer = json.loads(raw)["label"]
        except (json.JSONDecodeError, KeyError, TypeError):
            answer = ""                                        # should not happen with the schema
    return "TRAVEL" if answer.startswith("TRAVEL") else "OTHER" if answer.startswith("OTHER") else ""


def classify_with_understanding(text, model):
    """v4: the bot's Conversation Understanding call on a message alone (no conversation yet)."""
    from src.ner.extract import extract_entities
    from src.ner.rules import extract_slots
    from src.pipeline.interpreter import interpret
    slots = extract_slots(text, entities=extract_entities(text))
    u = interpret({"text": text, "history": [], **slots}, model)
    if u is None:
        return {"is_travel": True, "label": "", "raw": "", "seconds": 0.0}            # unusable answer -> travel
    label = "OTHER" if u["kind"] in ("small_talk", "off_topic") else "TRAVEL"
    return {"is_travel": label == "TRAVEL", "label": label, "raw": u["raw"], "seconds": u["seconds"]}


def classify_travel(text, model=DEFAULT_MODEL, version=3):
    """Return {"is_travel": bool, "label": TRAVEL / OTHER / "" (unclear), "raw": the model's answer, "seconds"}."""
    if version == 4:
        return classify_with_understanding(text, model)
    messages = build_messages(text, version)
    if version == 1:
        raw, seconds = chat(model, messages, temperature=0.0, max_tokens=5)
    else:
        raw, seconds = chat(model, messages, temperature=0.0, max_tokens=20, format=LABEL_SCHEMA)
    label = read_label(raw, version)
    return {"is_travel": label != "OTHER", "label": label, "raw": raw, "seconds": seconds}   # unclear -> travel
