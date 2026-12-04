"""Stage 4 - the Responder: turn the expert's `result` into the reply, in the conversation's language.

    1. prepare the data   keep what answers the question (5 cheapest hotels, facilities only if asked...)
    2. build the prompt   instructions + few-shot examples + the latest message + REQUEST (subject + the expert's
                          arguments) + DEFAULTS + DATA (as JSON text)
    3. Mistral writes     streamed (the app shows the words while they are written)
    4. check              numbers: every number in the reply must exist in the data -> otherwise REPLACE (user's choice)
                          language: lid.176 on the reply -> only FLAGGED in reply_checks (user's choice)
    5. fallback           a generic "data card" (the key facts as short lines) if Mistral fails or invents a number
"""
import copy
import json
import re
import time

from langgraph.config import get_stream_writer
from langgraph.runtime import Runtime

from src.lang_detect.detect import detect_language
from src.llm.ollama_client import chat_stream
from src.pipeline.chat_agent import LANGUAGE_NAMES
from src.pipeline.state import ChatState, Context

SYSTEM_PROMPT = """You are the assistant of a travel agency. Answer the user's request in {language}.
Use ONLY the facts in DATA. Never invent a number, a name or a time. Prices are in TND (Tunisian dinars).
If DATA says "found": false, explain the reason simply and offer what DATA suggests (other dates, the cheapest price...).
REQUEST says exactly what to answer: the subject, and the places, dates and amounts used to get DATA. Answer only
that: never talk about a place that is not in REQUEST or DATA, even if it came up earlier in the conversation.
Name dates as real dates (for example "Friday, November 27").
If DEFAULTS is not empty, say what you assumed (for example "departing from Tunis").
Climate data is a monthly average, not a forecast for that exact day.
Never add a translation or anything in brackets."""

# Solved examples (DATA -> answer), 3 per language: found and not found, + a follow-up (fr) that must talk only about
# the new city (Mistral used to describe the previous city too, with the new city's numbers) + a correction (en) that
# simply answers for the new date (Mistral used to echo the user's "non" as "I found nothing").
FEW_SHOT = [
    ("Latest message: flights to paris friday\n"
     "REQUEST: {\"subject\": \"flight_search\", \"origin\": \"Tunis\", \"destination\": \"Paris\", \"date\": \"2026-11-27\"}\n"
     "DEFAULTS: {\"origin\": \"Tunis\"}\n"
     "DATA: {\"origin\": \"Tunis\", \"destination\": \"Paris\", \"date\": \"2026-11-27\", \"found\": true, \"flights\": ["
     "{\"airline\": \"Transavia\", \"departure\": \"19:40\", \"arrival\": \"22:05\", \"price_tnd\": 415, \"checked_bag_kg\": 0}, "
     "{\"airline\": \"Tunisair\", \"departure\": \"19:45\", \"arrival\": \"22:10\", \"price_tnd\": 555, \"checked_bag_kg\": 23}]}",
     "Departing from Tunis, there are 2 flights to Paris on Friday, November 27: Transavia at 19:40, arriving at 22:05, "
     "for 415 TND without a checked bag, and Tunisair at 19:45, arriving at 22:10, for 555 TND with a 23 kg bag included."),
    ("Latest message: hotel a tozeur pas cher, moins de 50 dinars\n"
     "REQUEST: {\"subject\": \"hotel_price\", \"city\": \"Tozeur\", \"checkin\": \"2026-12-01\", \"checkout\": \"2026-12-02\", "
     "\"max_price\": 50}\nDEFAULTS: {\"nights\": 1}\n"
     "DATA: {\"city\": \"Tozeur\", \"checkin\": \"2026-12-01\", \"checkout\": \"2026-12-02\", \"nights\": 1, \"found\": false, "
     "\"reason\": \"no hotel under 50 TND per night\", \"cheapest_tnd\": 145}",
     "Je n'ai trouvé aucun hôtel à Tozeur à moins de 50 TND la nuit pour le 1er décembre : le moins cher commence à "
     "145 TND la nuit. J'ai compté une seule nuit, dites-moi si vous restez plus longtemps."),
    ("Latest message: météo à djerba en juillet ?\n"
     "REQUEST: {\"subject\": \"weather\", \"city\": \"Djerba\", \"date\": \"2026-07-15\"}\nDEFAULTS: {}\n"
     "DATA: {\"found\": true, \"city\": \"Djerba\", \"date\": \"2026-07-15\", \"temp_min\": 24, \"temp_max\": 33, "
     "\"condition\": \"sunny\", \"rain_days\": 0, \"sea_temp\": 26, \"note\": \"monthly climate average, not a day forecast\"}",
     "À Djerba en juillet, il fait chaud et ensoleillé : entre 24 et 33 °C, la mer est à 26 °C et il ne pleut pas. "
     "C'est une moyenne du mois, pas une prévision pour un jour précis."),
    ("Latest message: any flight from djerba to brussels on friday?\n"
     "REQUEST: {\"subject\": \"flight_search\", \"origin\": \"Djerba\", \"destination\": \"Brussels\", \"date\": \"2026-11-27\"}\n"
     "DEFAULTS: {}\n"
     "DATA: {\"origin\": \"Djerba\", \"destination\": \"Brussels\", \"date\": \"2026-11-27\", \"found\": false, "
     "\"reason\": \"this route only flies in summer (April to October)\"}",
     "There are no flights between Djerba and Brussels on Friday, November 27: this route only flies in summer, "
     "from April to October."),
    ("Latest message: et à tozeur ?\n"
     "REQUEST: {\"subject\": \"weather\", \"city\": \"Tozeur\", \"date\": \"2027-01-15\"}\nDEFAULTS: {}\n"
     "DATA: {\"found\": true, \"city\": \"Tozeur\", \"date\": \"2027-01-15\", \"temp_min\": 5, \"temp_max\": 17, "
     "\"condition\": \"sunny\", \"rain_days\": 2, \"sea_temp\": null, \"note\": \"monthly climate average, not a day forecast\"}",
     "À Tozeur en janvier, il fait beau : entre 5 et 17 °C, avec environ 2 jours de pluie dans le mois. "
     "C'est une moyenne du mois, pas une prévision pour un jour précis."),
    ("Latest message: no, rather on december 5\n"
     "REQUEST: {\"subject\": \"hotel_search\", \"city\": \"Hammamet\", \"checkin\": \"2026-12-05\", \"checkout\": \"2026-12-06\"}\n"
     "DEFAULTS: {\"nights\": 1}\n"
     "DATA: {\"city\": \"Hammamet\", \"checkin\": \"2026-12-05\", \"checkout\": \"2026-12-06\", \"nights\": 1, \"found\": true, "
     "\"hotels\": [{\"name\": \"Dar Nour\", \"stars\": 3, \"price_per_night_tnd\": 145, \"board\": \"bed_and_breakfast\", "
     "\"rating\": 6.3}, {\"name\": \"Yasmine Beach Resort\", \"stars\": 3, \"price_per_night_tnd\": 165, "
     "\"board\": \"bed_and_breakfast\", \"rating\": 7.0}]}",
     "For December 5 in Hammamet, here are the cheapest hotels:\n"
     "- Dar Nour (3 stars), 145 TND per night with breakfast, rating 6.3\n"
     "- Yasmine Beach Resort (3 stars), 165 TND per night with breakfast, rating 7.0\n"
     "I counted one night: tell me if you are staying longer."),
]


# ---------- 1. prepare the data ----------

def prepare_data(result):
    data = copy.deepcopy(result["data"])
    if "hotels" in data:
        data["hotels"] = data["hotels"][:5]                       # the 5 cheapest are enough to answer
        if result["topic"] != "hotel_facilities":
            for h in data["hotels"]:
                h.pop("facilities", None)                         # long lists, only useful for facility questions
    if "flights" in data:
        data["flights"] = data["flights"][:5]
    return data


# ---------- 4. the numbers check ----------

# A number in the reply, even stuck to letters after it ("165dt", "5km", "3pm"). Digits glued to letters BEFORE
# them are codes, not amounts ("TU721", "A320"). "1 285" / "1,285" are read as 1285.
REPLY_NUMBER = re.compile(r"(?<![A-Za-z\d])(\d{1,3}(?:[\u00a0\u202f ,.]\d{3})+|\d+(?:[.,]\d+)?)(?!\d)")


def _as_number(text):
    text = text.replace("\u00a0", " ").replace("\u202f", " ")      # non-breaking spaces (French "1 285")
    if re.fullmatch(r"\d{1,3}(?:[ ,.]\d{3})+", text):              # thousands separators
        return float(re.sub(r"[ ,.]", "", text))
    return float(text.replace(",", "."))


def numbers_in_reply(reply):
    return {_as_number(n) for n in REPLY_NUMBER.findall(reply)}


def allowed_numbers(*sources):
    """Every number written anywhere in the data / arguments / defaults / the user's messages, + list sizes."""
    text = " ".join(json.dumps(s, ensure_ascii=False) if not isinstance(s, str) else s for s in sources)
    # same reader as the reply ("30,000" = 30000) + plain numbers ("2026-11-27" = 2026, 11, 27)
    allowed = numbers_in_reply(text) | {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)}

    def sizes(x):
        if isinstance(x, list):
            allowed.add(float(len(x)))
            for y in x:
                sizes(y)
        elif isinstance(x, dict):
            for y in x.values():
                sizes(y)
    for s in sources:
        sizes(s)
    return allowed | {float(n) for n in range(0, 11)}            # 0-10: counts like "2 flights", "1 night"


# ---------- 5. the fallback: a generic data card ----------

LABELS = {   # a few common keys translated; other keys are shown as they are
    "price_tnd": {"en": "price", "fr": "prix"},
    "price_per_night_tnd": {"en": "per night", "fr": "par nuit"},
    "total_tnd": {"en": "total", "fr": "total"},
    "departure": {"en": "departure", "fr": "départ"},
    "arrival": {"en": "arrival", "fr": "arrivée"},
    "temp_min": {"en": "min", "fr": "min"},
    "temp_max": {"en": "max", "fr": "max"},
    "reason": {"en": "reason", "fr": "raison"},
}
CARD_TITLE = {
    True: {"en": "Here is what I found:", "fr": "Voici ce que j'ai trouvé :"},
    False: {"en": "Sorry, I found nothing:", "fr": "Désolé, je n'ai rien trouvé :"},
}


def data_card(data, lang):
    def label(k):
        return LABELS.get(k, {}).get(lang, k.replace("_tnd", " (TND)").replace("_", " "))

    def line(d):
        parts = []
        for k, v in d.items():
            if isinstance(v, list):
                v = ", ".join(str(x) for x in v)
            if v not in (None, "", []) and not isinstance(v, dict):
                parts.append(f"{label(k)}: {v}")
        return " · ".join(parts)

    lines = [CARD_TITLE[bool(data.get("found"))][lang]]
    lists = [v for v in data.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
    lines.append(line({k: v for k, v in data.items() if k != "found" and not (isinstance(v, list) and v and isinstance(v[0], dict))}))
    for items in lists:
        lines += ["- " + line(item) for item in items]
    return "\n".join(l for l in lines if l)


# ---------- the node ----------


def responder_node(state: ChatState, runtime: Runtime[Context]):
    t = time.perf_counter()
    lang = state.get("conv_lang") or "en"
    result = state["result"]
    data = prepare_data(result)
    users = [h["text"] for h in state.get("history", []) if h["role"] == "user"][-3:]     # the request may span turns
    # Mistral sees only the LATEST message + the structured REQUEST (subject + the expert's arguments). It used to
    # see the last 3 messages and then answered the old question too ("and in tozeur?" -> Djerba AND Tozeur).
    # The 3 messages are still used by the numbers check (a number the user wrote may be repeated).
    asked = {"subject": result["topic"], **result["arguments"]}
    request = (f"Latest message: {users[-1] if users else ''}\nREQUEST: {json.dumps(asked, ensure_ascii=False)}\n"
               f"DEFAULTS: {json.dumps(result['defaults_used'], ensure_ascii=False)}\n"
               f"DATA: {json.dumps(data, ensure_ascii=False)}")

    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(language=LANGUAGE_NAMES[lang])}]
    for example, answer in FEW_SHOT:
        messages += [{"role": "user", "content": example}, {"role": "assistant", "content": answer}]
    messages.append({"role": "user", "content": request})

    write = get_stream_writer()
    pieces, checks = [], {}
    try:
        # long answers are fine (user's choice): 600 tokens is only a safety cap; 150 s = really stuck
        for piece in chat_stream(runtime.context.llm_model, messages, max_tokens=600, total_timeout=150):
            pieces.append(piece)
            write({"token": piece})
        reply = "".join(pieces).strip()
        if not reply:
            raise ValueError("empty answer")
        invented = numbers_in_reply(reply) - allowed_numbers(data, result["arguments"], result["defaults_used"], users)
        checks["numbers_ok"] = not invented
        checks["invented_numbers"] = sorted(invented)
        detected, conf = detect_language(reply)
        checks["language_ok"] = detected == lang
        checks["reply_language"] = f"{detected} ({conf:.0%})"
        if invented:                                              # 1a: never leave a wrong number on screen
            reply = data_card(data, lang)
            write({"replace": reply})
            checks["source"] = "fallback (invented numbers)"
        else:
            checks["source"] = "mistral"
    except Exception as error:                                    # Ollama down / error / stuck 150 s
        reply = data_card(data, lang)
        write({"replace": reply})
        checks["source"] = f"fallback ({type(error).__name__})"
    return {"reply": reply, "reply_checks": checks, "history": [{"role": "bot", "text": reply}],
            "timings": {"responder": time.perf_counter() - t}}
