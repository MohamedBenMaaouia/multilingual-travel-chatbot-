"""Stage 4 - the Responder: turn the experts' `results` into the reply, in the conversation's language.

For each result (two when the message had two requests), one after the other:
    1. prepare the data   keep what answers the question (5 cheapest hotels, facilities only if asked...)
    2. dates in words     written by CODE in the user's language ("vendredi 27 novembre"): Mistral 7B cannot work out
                          weekdays, so it only copies them (the DATES line)
    3. build the prompt   instructions + few-shot examples + the latest message + REQUEST (subject + the expert's
                          arguments) + DEFAULTS + DATES + DATA (as JSON text)
    4. Mistral writes     streamed (the app shows the words while they are written)
    5. check              numbers: every number in the reply must exist in the data -> otherwise REPLACE (user's choice)
                          weekdays: every weekday named must be one of the dates' -> otherwise REPLACE
                          language: lid.176 on the reply -> only FLAGGED in reply_checks (user's choice)
    6. fallback           a generic "data card" (the key facts as short lines) if Mistral fails or a check fails
Then, if the Supervisor asked for it (`ask_after`: the second request misses information), the Clarifier's
question is added at the end.
"""
import copy
import json
import re
import time
from datetime import date

from langgraph.config import get_stream_writer
from langgraph.runtime import Runtime

from src.lang_detect.detect import detect_language
from src.llm.ollama_client import chat_stream
from src.pipeline.chat_agent import LANGUAGE_NAMES
from src.pipeline.clarifier import QUESTIONS
from src.pipeline.state import ChatState, Context

SYSTEM_PROMPT = """You are the assistant of a travel agency. Answer the user's request in {language}.
Use ONLY the facts in DATA. Never invent a number, a name or a time. Prices are in TND (Tunisian dinars).
If DATA says "found": false, explain the reason simply and offer what DATA suggests (other dates, the cheapest price...).
REQUEST says exactly what to answer: the subject, and the places, dates and amounts used to get DATA. Answer only
that: never talk about a place that is not in REQUEST or DATA, even if it came up earlier in the conversation.
DATES gives each date in words: write dates exactly like that, never as 2026-11-27 and never with another weekday.
If DATA has "refined", the results were filtered or sorted for the user's new wish: say so briefly, then list them.
If DEFAULTS is not empty, say what you assumed (for example "departing from Tunis").
Climate data is a monthly average, not a forecast for that exact day.
Never add a translation or anything in brackets."""

# Solved examples (DATA -> answer), 3 per language: found and not found, + a follow-up (fr) that must talk only about
# the new city (Mistral used to describe the previous city too, with the new city's numbers) + a correction (en) that
# simply answers for the new date (Mistral used to echo the user's "non" as "I found nothing").
FEW_SHOT = [
    ("Latest message: flights to paris friday\n"
     "REQUEST: {\"subject\": \"flight_search\", \"origin\": \"Tunis\", \"destination\": \"Paris\", \"date\": \"2026-11-27\"}\n"
     "DEFAULTS: {\"origin\": \"Tunis\"}\nDATES: {\"2026-11-27\": \"Friday, November 27\"}\n"
     "DATA: {\"origin\": \"Tunis\", \"destination\": \"Paris\", \"date\": \"2026-11-27\", \"found\": true, \"flights\": ["
     "{\"airline\": \"Transavia\", \"departure\": \"19:40\", \"arrival\": \"22:05\", \"price_tnd\": 415, \"checked_bag_kg\": 0}, "
     "{\"airline\": \"Tunisair\", \"departure\": \"19:45\", \"arrival\": \"22:10\", \"price_tnd\": 555, \"checked_bag_kg\": 23}]}",
     "Departing from Tunis, there are 2 flights to Paris on Friday, November 27: Transavia at 19:40, arriving at 22:05, "
     "for 415 TND without a checked bag, and Tunisair at 19:45, arriving at 22:10, for 555 TND with a 23 kg bag included."),
    ("Latest message: hotel a tozeur pas cher, moins de 50 dinars\n"
     "REQUEST: {\"subject\": \"hotel_price\", \"city\": \"Tozeur\", \"checkin\": \"2026-12-01\", \"checkout\": \"2026-12-02\", "
     "\"max_price\": 50}\nDEFAULTS: {\"nights\": 1}\n"
     "DATES: {\"2026-12-01\": \"mardi 1er décembre\", \"2026-12-02\": \"mercredi 2 décembre\"}\n"
     "DATA: {\"city\": \"Tozeur\", \"checkin\": \"2026-12-01\", \"checkout\": \"2026-12-02\", \"nights\": 1, \"found\": false, "
     "\"reason\": \"no hotel under 50 TND per night\", \"cheapest_tnd\": 145}",
     "Je n'ai trouvé aucun hôtel à Tozeur à moins de 50 TND la nuit pour le mardi 1er décembre : le moins cher commence "
     "à 145 TND la nuit. J'ai compté une seule nuit, dites-moi si vous restez plus longtemps."),
    ("Latest message: météo à djerba en juillet ?\n"
     "REQUEST: {\"subject\": \"weather\", \"city\": \"Djerba\", \"date\": \"2026-07-15\"}\nDEFAULTS: {}\n"
     "DATES: {\"2026-07-15\": \"juillet\"}\n"
     "DATA: {\"found\": true, \"city\": \"Djerba\", \"date\": \"2026-07-15\", \"temp_min\": 24, \"temp_max\": 33, "
     "\"condition\": \"sunny\", \"rain_days\": 0, \"sea_temp\": 26, \"note\": \"monthly climate average, not a day forecast\"}",
     "À Djerba en juillet, il fait chaud et ensoleillé : entre 24 et 33 °C, la mer est à 26 °C et il ne pleut pas. "
     "C'est une moyenne du mois, pas une prévision pour un jour précis."),
    ("Latest message: any flight from djerba to brussels on friday?\n"
     "REQUEST: {\"subject\": \"flight_search\", \"origin\": \"Djerba\", \"destination\": \"Brussels\", \"date\": \"2026-11-27\"}\n"
     "DEFAULTS: {}\nDATES: {\"2026-11-27\": \"Friday, November 27\"}\n"
     "DATA: {\"origin\": \"Djerba\", \"destination\": \"Brussels\", \"date\": \"2026-11-27\", \"found\": false, "
     "\"reason\": \"this route only flies in summer (April to October)\"}",
     "There are no flights between Djerba and Brussels on Friday, November 27: this route only flies in summer, "
     "from April to October."),
    ("Latest message: et à tozeur ?\n"
     "REQUEST: {\"subject\": \"weather\", \"city\": \"Tozeur\", \"date\": \"2027-01-15\"}\nDEFAULTS: {}\n"
     "DATES: {\"2027-01-15\": \"janvier 2027\"}\n"
     "DATA: {\"found\": true, \"city\": \"Tozeur\", \"date\": \"2027-01-15\", \"temp_min\": 5, \"temp_max\": 17, "
     "\"condition\": \"sunny\", \"rain_days\": 2, \"sea_temp\": null, \"note\": \"monthly climate average, not a day forecast\"}",
     "À Tozeur en janvier, il fait beau : entre 5 et 17 °C, avec environ 2 jours de pluie dans le mois. "
     "C'est une moyenne du mois, pas une prévision pour un jour précis."),
    ("Latest message: no, rather on december 5\n"
     "REQUEST: {\"subject\": \"hotel_search\", \"city\": \"Hammamet\", \"checkin\": \"2026-12-05\", \"checkout\": \"2026-12-06\"}\n"
     "DEFAULTS: {\"nights\": 1}\n"
     "DATES: {\"2026-12-05\": \"Saturday, December 5\", \"2026-12-06\": \"Sunday, December 6\"}\n"
     "DATA: {\"city\": \"Hammamet\", \"checkin\": \"2026-12-05\", \"checkout\": \"2026-12-06\", \"nights\": 1, \"found\": true, "
     "\"hotels\": [{\"name\": \"Dar Nour\", \"stars\": 3, \"price_per_night_tnd\": 145, \"board\": \"bed_and_breakfast\", "
     "\"rating\": 6.3}, {\"name\": \"Yasmine Beach Resort\", \"stars\": 3, \"price_per_night_tnd\": 165, "
     "\"board\": \"bed_and_breakfast\", \"rating\": 7.0}]}",
     "For Saturday, December 5 in Hammamet, here are the cheapest hotels:\n"
     "- Dar Nour (3 stars), 145 TND per night with breakfast, rating 6.3\n"
     "- Yasmine Beach Resort (3 stars), 165 TND per night with breakfast, rating 7.0\n"
     "I counted one night: tell me if you are staying longer."),
]


# ---------- 1. prepare the data ----------

def prepare_data(result):
    data = copy.deepcopy(result["data"])
    if "hotels" in data:
        data["hotels"] = data["hotels"][:5]                       # the 5 cheapest are enough to answer
        if result["topic"] != "hotel_facilities" and result.get("arguments", {}).get("refine") != "facility":
            for h in data["hotels"]:
                h.pop("facilities", None)                         # long lists, only useful for facility questions
    if "flights" in data:
        data["flights"] = data["flights"][:5]
    return data


# ---------- 2. dates in words (written by code, never by Mistral) ----------

MONTHS = {"en": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
                 "November", "December"],
          "fr": ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
                 "novembre", "décembre"]}
WEEKDAYS = {"en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
            "fr": ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]}
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def date_words(iso, lang, today=None, month_only=False):
    """'2026-11-27' -> 'Friday, November 27' / 'vendredi 27 novembre' (+ the year if it is not this year).
    month_only (climate data = a monthly average): 'July' / 'juillet'."""
    d = date.fromisoformat(iso)
    other_year = today is None or d.year != today.year
    month = MONTHS[lang][d.month - 1]
    if month_only:
        return month + (f" {d.year}" if other_year else "")
    weekday = WEEKDAYS[lang][d.weekday()]
    if lang == "en":
        return f"{weekday}, {month} {d.day}" + (f", {d.year}" if other_year else "")
    return f"{weekday} {'1er' if d.day == 1 else d.day} {month}" + (f" {d.year}" if other_year else "")


def dates_in_words(result, data, lang, today):
    """Every ISO date of the request and the data -> its words, for the DATES line."""
    text = json.dumps([result["arguments"], data], ensure_ascii=False)
    month_only = result["topic"] == "weather"
    return {iso: date_words(iso, lang, today, month_only) for iso in sorted(set(ISO_DATE.findall(text)))}


# ---------- 5. the checks ----------

# A number in the reply, even stuck to letters after it ("165dt", "5km", "3pm"). Digits glued to letters BEFORE
# them are codes, not amounts ("TU721", "A320"). "1 285" / "1,285" are read as 1285.
REPLY_NUMBER = re.compile(r"(?<![A-Za-z\d])(\d{1,3}(?:[   ,.]\d{3})+|\d+(?:[.,]\d+)?)(?!\d)")


def _as_number(text):
    text = text.replace(" ", " ").replace(" ", " ")      # non-breaking spaces (French "1 285")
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


ALL_WEEKDAYS = {w.lower() for names in WEEKDAYS.values() for w in names}


def weekdays_in(text):
    low = text.lower()
    return {w for w in ALL_WEEKDAYS if re.search(rf"(?<!\w){w}s?(?!\w)", low)}


def wrong_weekdays(reply, *sources):
    """Weekdays named in the reply that appear nowhere in the dates in words, the data or the user's messages."""
    allowed = weekdays_in(" ".join(json.dumps(s, ensure_ascii=False) if not isinstance(s, str) else s
                                   for s in sources))
    return sorted(weekdays_in(reply) - allowed)


# ---------- 6. the fallback: a generic data card ----------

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


def data_card(data, lang, today=None, month_only=False):
    def label(k):
        return LABELS.get(k, {}).get(lang, k.replace("_tnd", " (TND)").replace("_", " "))

    def value(v):
        if isinstance(v, list):
            return ", ".join(value(x) for x in v)
        if isinstance(v, str) and ISO_DATE.fullmatch(v):
            return date_words(v, lang, today, month_only)          # dates in words here too
        return str(v)

    def line(d):
        return " · ".join(f"{label(k)}: {value(v)}" for k, v in d.items()
                          if v not in (None, "", []) and not isinstance(v, dict))

    lines = [CARD_TITLE[bool(data.get("found"))][lang]]
    lists = [v for v in data.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
    lines.append(line({k: v for k, v in data.items() if k != "found" and not (isinstance(v, list) and v and isinstance(v[0], dict))}))
    for items in lists:
        lines += ["- " + line(item) for item in items]
    return "\n".join(l for l in lines if l)


# ---------- the node ----------

def write_answer(result, lang, users, today, model, write, before):
    """Steps 1-6 for ONE result -> (reply, checks). `before` = the text already shown (a previous answer)."""
    data = prepare_data(result)
    dates = dates_in_words(result, data, lang, today)
    # Mistral sees only the LATEST message + the structured REQUEST (subject + the expert's arguments). It used to
    # see the last 3 messages and then answered the old question too ("and in tozeur?" -> Djerba AND Tozeur).
    # The 3 messages are still used by the checks (a number or a weekday the user wrote may be repeated).
    asked = {"subject": result["topic"], **result["arguments"]}
    request = (f"Latest message: {users[-1] if users else ''}\nREQUEST: {json.dumps(asked, ensure_ascii=False)}\n"
               f"DEFAULTS: {json.dumps(result['defaults_used'], ensure_ascii=False)}\n"
               f"DATES: {json.dumps(dates, ensure_ascii=False)}\n"
               f"DATA: {json.dumps(data, ensure_ascii=False)}")
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(language=LANGUAGE_NAMES[lang])}]
    for example, answer in FEW_SHOT:
        messages += [{"role": "user", "content": example}, {"role": "assistant", "content": answer}]
    messages.append({"role": "user", "content": request})

    card = data_card(data, lang, today, month_only=result["topic"] == "weather")
    pieces, checks = [], {}
    try:
        # long answers are fine (user's choice): 600 tokens is only a safety cap; 150 s = really stuck
        for piece in chat_stream(model, messages, max_tokens=600, total_timeout=150):
            pieces.append(piece)
            write({"token": piece})
        reply = "".join(pieces).strip()
        if not reply:
            raise ValueError("empty answer")
        invented = numbers_in_reply(reply) - allowed_numbers(data, result["arguments"], result["defaults_used"], users)
        bad_days = wrong_weekdays(reply, dates, data, users)
        checks["numbers_ok"], checks["invented_numbers"] = not invented, sorted(invented)
        checks["dates_ok"], checks["wrong_weekdays"] = not bad_days, bad_days
        detected, conf = detect_language(reply)
        checks["language_ok"] = detected == lang
        checks["reply_language"] = f"{detected} ({conf:.0%})"
        if invented or bad_days:                                  # never leave a wrong number or weekday on screen
            reply = card
            write({"replace": before + reply})
            checks["source"] = "fallback (" + ("invented numbers" if invented else "wrong weekday") + ")"
        else:
            checks["source"] = "mistral"
    except Exception as error:                                    # Ollama down / error / stuck 150 s
        reply = card
        write({"replace": before + reply})
        checks["source"] = f"fallback ({type(error).__name__})"
    return reply, checks


def merge_checks(all_checks):
    """One answer: its checks. Two answers: every check must pass for both."""
    if len(all_checks) == 1:
        return all_checks[0]
    merged = {"answers": all_checks, "source": ", ".join(c["source"] for c in all_checks)}
    for key in ("numbers_ok", "dates_ok", "language_ok"):
        merged[key] = all(c.get(key, True) for c in all_checks)
    merged["invented_numbers"] = sorted({n for c in all_checks for n in c.get("invented_numbers", [])})
    merged["wrong_weekdays"] = sorted({d for c in all_checks for d in c.get("wrong_weekdays", [])})
    return merged


def responder_node(state: ChatState, runtime: Runtime[Context]):
    t = time.perf_counter()
    lang = state.get("conv_lang") or "en"
    results = state["results"]
    users = [h["text"] for h in state.get("history", []) if h["role"] == "user"][-3:]     # the request may span turns
    write = get_stream_writer()
    text, all_checks = "", []
    for i, result in enumerate(results):
        if i:
            text += "\n\n"
            write({"token": "\n\n"})
        reply, checks = write_answer(result, lang, users, runtime.context.today, runtime.context.llm_model, write, text)
        text += reply
        all_checks.append(checks)
    if state.get("ask_after"):                                    # the second request misses information: ask
        question = "\n\n" + QUESTIONS[state["ask_after"]][lang]
        text += question
        write({"token": question})
    return {"reply": text, "reply_checks": merge_checks(all_checks), "history": [{"role": "bot", "text": text}],
            "result": results[0], "last_results": results, "timings": {"responder": time.perf_counter() - t}}
