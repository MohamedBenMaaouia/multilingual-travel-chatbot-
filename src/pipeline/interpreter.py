"""Stage 1, last step - the Conversation Understanding call (Mistral): WHAT is the user doing with this message?

The other models read the message alone: lid.176 (language), NER + rules (places, dates, amounts), the classifier
(subject). None of them knows the conversation, so "and in tozeur?", "no, the day after", "anything cheaper?" or
"et pour les hôtels là-bas ?" make no sense to them. This call gives Mistral what they cannot see:

    the memory      current subject, the information already collected, the question the bot is waiting for,
                    a one-line summary of the last results
    the last turn   the bot's last message
    the evidence    what NER + rules found in the new message (places, dates, amounts...)
    the message

and Mistral answers with a FIXED format (a JSON schema forces it, like the travel filter v3):

    {"kind": "follow_up", "subject": "weather"}                       kind = one of KINDS below
    {"kind": "two_requests", "subject": "flight_search", "subject2": "hotel_search"}

Mistral does NOT extract places or dates (NER + rules do, they are measured and reliable) and does NOT decide the
route: the Supervisor checks its answer against the evidence and the memory, and can overrule it (supervisor.py).
It replaces the travel-filter call (same cost, one call): "off_topic" / "small_talk" = the filter's OTHER.
If the call fails (Ollama down, broken answer), `understood` is None and the Supervisor uses its rules alone.
"""
import json

from src.labels import SUBCAT_TO_CAT
from src.llm.ollama_client import chat

KINDS = ["new_request", "answer", "follow_up", "correction", "refine", "two_requests",
         "small_talk", "off_topic", "unclear"]
SUBJECTS = [*SUBCAT_TO_CAT, "none"]

SCHEMA = {"type": "object",
          "properties": {"kind": {"type": "string", "enum": KINDS},
                         "subject": {"type": "string", "enum": SUBJECTS},
                         "subject2": {"type": "string", "enum": SUBJECTS}},
          "required": ["kind", "subject"]}

SYSTEM_PROMPT = """You are the understanding step of a travel agency chatbot. Messages are in English or French.
Read the memory of the conversation and the user's new message, and say what the user is doing.

Travel subjects the bot can answer:
- flight_search: flights, schedules, which airlines fly a route
- flight_price: the price of a flight ticket
- baggage: luggage allowance and rules of an airline
- hotel_search: find a hotel or a place to sleep
- hotel_price: the price of a hotel
- hotel_facilities: hotel services (pool, wifi, parking, breakfast, spa...)
- car_rental: renting a car, driving
- transfer_taxi: taxi or transfer to or from the airport
- public_transport: buses, trains, metro, louages in a city
- weather: weather, temperature, climate
- activities: things to do, places to visit, food to try
- visa_documents: visa, passport, documents to enter a country
- exchange_rate: currency exchange, converting an amount
- trip_cost: total cost or budget of a trip
- payment_methods: how to pay at a destination (cards, cash, mobile payment)

Kinds of message:
- new_request: a travel question on a subject (give the subject)
- answer: the user answers the question the bot is waiting for
- follow_up: the same subject again with another place, date, amount, number of people or nights ("and in Sousse?")
- correction: the user corrects something they said ("no, the day after", "I meant Sfax")
- refine: the user wants another choice among the results the bot just gave ("anything cheaper?", "one with a pool")
- two_requests: two different travel subjects in one message (give subject and subject2)
- small_talk: greeting, thanks, goodbye, "ok", "how are you?", "what can you do?"
- off_topic: not about travel (cooking, health, sport, school, general knowledge...), even if it names a city.
  Paying at a destination (cards, cash, phone), getting around, eating out and prices there ARE travel.
- unclear: you cannot tell what the user wants
For answer, follow_up, correction and refine, the subject is the one in memory unless the message asks for another.
For small_talk, off_topic and unclear, the subject is "none"."""

# Solved examples, shown as previous turns (few-shot). Hand-written, en + fr, one or two per kind.
FEW_SHOT = [
    ("Memory: nothing yet\nFound in the message: places: Paris (destination) · dates: 2026-11-27\n"
     "New message: flights to paris on friday",
     {"kind": "new_request", "subject": "flight_search"}),
    ("Memory: subject weather · known: place=Djerba, date=2027-07-01 · waiting for: nothing · "
     "last results: weather in Djerba\nBot's last message: In Djerba in July it is hot and sunny...\n"
     "Found in the message: places: Tozeur\nNew message: et à tozeur ?",
     {"kind": "follow_up", "subject": "weather"}),
    ("Memory: subject hotel_search · known: place=Sousse · waiting for: date · last results: none\n"
     "Bot's last message: For which date?\nFound in the message: dates: 2026-11-27\nNew message: vendredi",
     {"kind": "answer", "subject": "hotel_search"}),
    ("Memory: subject flight_search · known: origin=Tunis, destination=Paris, date=2026-11-26 · waiting for: nothing"
     " · last results: 3 flights Tunis -> Paris\nBot's last message: There are 3 flights to Paris tomorrow...\n"
     "Found in the message: dates: 2026-11-27\nNew message: no, the day after tomorrow",
     {"kind": "correction", "subject": "flight_search"}),
    ("Memory: subject hotel_search · known: place=Hammamet, date=2026-12-05 · waiting for: nothing · "
     "last results: 5 hotels in Hammamet\nBot's last message: Here are the cheapest hotels in Hammamet...\n"
     "Found in the message: nothing\nNew message: il y en a un avec un spa ?",
     {"kind": "refine", "subject": "hotel_search"}),
    ("Memory: subject weather · known: place=Tozeur, date=2026-11-26 · waiting for: nothing · "
     "last results: weather in Tozeur\nBot's last message: In Tozeur in November...\n"
     "Found in the message: nothing\nNew message: what can I visit there?",
     {"kind": "new_request", "subject": "activities"}),
    ("Memory: nothing yet\nFound in the message: places: Morocco\n"
     "New message: est-ce qu'on peut payer avec sa carte bancaire au Maroc ?",
     {"kind": "new_request", "subject": "payment_methods"}),
    ("Memory: nothing yet\nFound in the message: places: Rome (destination) · dates: 2026-12-05\n"
     "New message: un vol pour Rome le 5 décembre et un hôtel sur place",
     {"kind": "two_requests", "subject": "flight_search", "subject2": "hotel_search"}),
    ("Memory: subject weather · known: place=Sfax · waiting for: nothing · last results: weather in Sfax\n"
     "Bot's last message: In Sfax tomorrow...\nFound in the message: places: Sfax\n"
     "New message: give me a recipe from sfax",
     {"kind": "off_topic", "subject": "none"}),
    ("Memory: subject exchange_rate · known: from_currency=EUR, amount=100 · waiting for: nothing · "
     "last results: exchange EUR -> TND\nBot's last message: 100 euros are worth 340 dinars.\n"
     "Found in the message: nothing\nNew message: merci, au revoir",
     {"kind": "small_talk", "subject": "none"}),
    ("Memory: nothing yet\nFound in the message: nothing\nNew message: the thing",
     {"kind": "unclear", "subject": "none"}),
]


def summarize_results(results):
    """One line about the last results, so Mistral knows there is something to refine."""
    if not results:
        return "none"
    parts = []
    for r in results:
        data, args = r.get("data") or {}, r.get("arguments") or {}
        if data.get("hotels"):
            parts.append(f"{len(data['hotels'])} hotels in {data.get('city')}")
        elif data.get("flights") or data.get("timetable"):
            n = len(data.get("flights") or data.get("timetable"))
            parts.append(f"{n} flights {args.get('origin')} -> {args.get('destination')}")
        elif data.get("found"):
            place = args.get("city") or args.get("place") or args.get("destination") or args.get("from_currency") or ""
            parts.append(f"{r['topic'].replace('_', ' ')} {place}".strip())
        else:
            parts.append(f"{r['topic'].replace('_', ' ')}: nothing found")
    return ", ".join(parts)


def describe_evidence(state):
    """What NER + rules found in the new message, in one line."""
    parts = []
    places = [f"{p['canonical']} ({p['role']})" if p["role"] != "location" else p["canonical"]
              for p in state.get("places", []) if p.get("canonical")]
    if places:
        parts.append("places: " + ", ".join(places))
    dates = [d["date"] for d in state.get("dates", []) if d.get("date")]
    if dates:
        parts.append("dates: " + ", ".join(dates))
    amounts = [f"{c['amount']:g} {c['code']}" if c["amount"] is not None else c["code"]
               for c in state.get("currencies", [])]
    if amounts:
        parts.append("amounts: " + ", ".join(amounts))
    if state.get("counts"):
        parts.append("counts: " + ", ".join(f"{n} {unit}" for unit, n in state["counts"].items()))
    if state.get("airlines"):
        parts.append("airlines: " + ", ".join(state["airlines"]))
    return " · ".join(parts) or "nothing"


def build_request(state):
    """The variable part of the prompt: memory + the bot's last message + evidence + the new message."""
    topic = state.get("topic")
    if topic:
        known = ", ".join(f"{k}={v}" for k, v in (state.get("slots") or {}).items() if k != "place_kind") or "nothing"
        pending = state.get("pending") or {}
        memory = (f"subject {topic} · known: {known} · waiting for: {pending.get('slot') or 'nothing'} · "
                  f"last results: {summarize_results(state.get('last_results'))}")
    else:
        memory = "nothing yet"
    lines = [f"Memory: {memory}"]
    bot = [h["text"] for h in state.get("history", []) if h["role"] == "bot"]
    if topic and bot:
        lines.append(f"Bot's last message: {bot[-1][:150]}" + ("..." if len(bot[-1]) > 150 else ""))
    lines += [f"Found in the message: {describe_evidence(state)}", f"New message: {state['text']}"]
    return "\n".join(lines)


def build_messages(state):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example, answer in FEW_SHOT:
        messages += [{"role": "user", "content": example},
                     {"role": "assistant", "content": json.dumps(answer)}]
    return messages + [{"role": "user", "content": build_request(state)}]


def read_answer(raw):
    """Mistral's JSON -> {"kind", "subject", "subject2"} with only valid values, or None if unusable."""
    try:
        out = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(out, dict) or out.get("kind") not in KINDS:
        return None
    subjects = [out.get(k) if out.get(k) in SUBCAT_TO_CAT else None for k in ("subject", "subject2")]
    return {"kind": out["kind"], "subject": subjects[0], "subject2": subjects[1]}


def interpret(state, model):
    """-> {"kind", "subject", "subject2", "raw", "seconds"} or None if the answer is unusable.
    Raises if Ollama fails (the node catches it)."""
    raw, seconds = chat(model, build_messages(state), temperature=0.0, max_tokens=40, format=SCHEMA)
    out = read_answer(raw)
    return {**out, "raw": raw, "seconds": round(seconds, 2)} if out else None
