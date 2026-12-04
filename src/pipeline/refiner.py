"""Stage 3 - the Refiner: "anything cheaper?", "one with a pool", "the earliest one", "with a checked bag".

The user wants ANOTHER CHOICE AMONG THE RESULTS ALREADY FOUND, not a new search. The memory keeps the last results
(`last_results`, the full answer of the data tool: every hotel of the city, every flight of the day), so the Refiner
simply filters or re-sorts them with plain code. No LLM, no new tool call, instant, and nothing can be invented.

    1. what to do    refine_op(): from the words of the message ("moins cher" -> cheaper, "piscine" -> pool)
    2. on what       the last result that has a list this operation applies to (hotels or flights)
    3. do it         filter / sort the list -> a new `result`, with "refine" in its arguments
The Responder then writes the answer from it, like for any expert.

The Supervisor decides WHEN to refine (Mistral said "refine", or the message is clearly one), and only sends the
message here if refine_op() found an operation AND a last result can take it; otherwise it handles it differently.
"""
import re
import time

from langgraph.runtime import Runtime

from src.pipeline.state import ChatState, Context

# Facility words -> the facility names used in hotels.csv
FACILITIES = {
    "pool": ["pool", "swimming", "piscine"],
    "spa": ["spa"],
    "wifi": ["wifi", "wi-fi", "internet"],
    "parking": ["parking", "car park", "garer"],
    "gym": ["gym", "fitness", "salle de sport"],
    "private_beach": ["beach", "plage"],
    "kids_club": ["kids", "children", "enfants", "club enfant"],
    "breakfast_included": ["breakfast", "petit-déjeuner", "petit déjeuner", "petit dej"],
    "airport_shuttle": ["shuttle", "navette"],
    "restaurant": ["restaurant"],
    "hammam": ["hammam"],
    "halal_food": ["halal"],
    "wheelchair_access": ["wheelchair", "accessible", "fauteuil roulant", "handicap"],
    "air_conditioning": ["air conditioning", "air-conditioning", "climatisation", "clim"],
}

# Operation -> words (checked in this order: the first operation with a word in the message wins)
OPERATIONS = [
    ("with_bag", ["checked bag", "baggage", "luggage", "suitcase", "bagage", "valise", "soute"]),
    ("direct", ["direct", "nonstop", "non-stop", "sans escale"]),
    ("cheaper", ["cheap", "cheaper", "cheapest", "less expensive", "lower price", "budget", "moins cher",
                 "moins chère", "pas cher", "pas chère", "le moins", "économique", "petit prix"]),
    ("best_rated", ["best rated", "best reviews", "reviews", "rating", "best one", "the best", "mieux noté",
                    "meilleur", "meilleure", "avis", "note"]),
    ("more_stars", ["star", "stars", "étoile", "étoiles", "luxury", "luxurious", "luxe", "luxueux", "upscale",
                    "chic", "haut de gamme"]),
    ("earlier", ["earlier", "earliest", "early", "morning", "first one", "plus tôt", "le matin", "tôt",
                 "premier"]),
    ("later", ["later", "latest", "evening", "last one", "plus tard", "le soir", "dernier", "tard"]),
]

# Which operations each kind of list can take
APPLIES = {"hotels": {"cheaper", "best_rated", "more_stars", "facility"},
           "flights": {"cheaper", "earlier", "later", "with_bag", "direct", "airline"},
           "timetable": {"cheaper", "earlier", "later", "direct", "airline"}}


def _has(low, word):
    return re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", low) is not None


def refine_op(text, airlines=()):
    """The message -> (operation, detail) or (None, None). detail = the facility, the airline or the star count."""
    low = text.lower().replace("’", "'")
    for facility, words in FACILITIES.items():
        if any(_has(low, w) for w in words):
            return "facility", facility
    if airlines:
        return "airline", airlines[0]
    for op, words in OPERATIONS:
        if any(_has(low, w) for w in words):
            if op == "more_stars":
                n = re.search(r"(\d)\s*(?:stars?|étoiles?|\*)", low)
                return op, int(n.group(1)) if n else None
            return op, None
    return None, None


def result_list(result):
    """(kind of list, the list) of a result: hotels, flights of a day or a weekly timetable."""
    data = (result or {}).get("data") or {}
    for key in ("hotels", "flights", "timetable"):
        if data.get(key):
            return key, data[key]
    return None, None


def find_target(results, op):
    """The last result whose list can take this operation (None if there is none)."""
    for r in reversed(results or []):
        kind, items = result_list(r)
        if kind and op in APPLIES[kind]:
            return r
    return None


def _price(item):
    return item.get("price_per_night_tnd", item.get("price_tnd", item.get("price_from_tnd", 0)))


def apply_op(kind, items, op, detail):
    """-> (the new list, a short note saying what was done). An empty list = nothing matches."""
    if op == "cheaper":
        return sorted(items, key=_price)[:3], "cheapest first; these are the cheapest options found"
    if op == "best_rated":
        return sorted(items, key=lambda h: -h["rating"])[:3], "best rated first (rating out of 10)"
    if op == "more_stars":
        if detail:
            return [h for h in items if h["stars"] == detail], f"only {detail}-star hotels"
        return sorted(items, key=lambda h: (-h["stars"], _price(h)))[:3], "most stars first"
    if op == "facility":
        return [h for h in items if detail in h["facilities"]], f"only hotels with {detail.replace('_', ' ')}"
    if op == "earlier":
        return sorted(items, key=lambda f: f["departure"])[:3], "earliest departure first"
    if op == "later":
        return sorted(items, key=lambda f: f["departure"], reverse=True)[:3], "latest departure first"
    if op == "with_bag":
        return [f for f in items if f["checked_bag_kg"] > 0], "only flights with a checked bag included"
    if op == "direct":
        return [f for f in items if f["stops"] == 0], "only direct flights"
    if op == "airline":
        return [f for f in items if f["airline"].lower() == detail.lower()], f"only {detail} flights"
    raise ValueError(op)


def refine(result, op, detail):
    """A last result + an operation -> a new result for the Responder."""
    kind, items = result_list(result)
    chosen, note = apply_op(kind, items, op, detail)
    data = {k: v for k, v in result["data"].items() if k != kind}
    if chosen:
        data = {**data, "found": True, "refined": note, kind: chosen}
    else:
        data = {**data, "found": False, "reason": f"none of the {len(items)} results found matches ({note})"}
    args = {**result["arguments"], "refine": op}
    if detail is not None:
        args["refine_detail"] = detail
    return {"topic": result["topic"], "tool": "refine", "arguments": args, "defaults_used": {}, "data": data}


def refine_node(state: ChatState, runtime: Runtime[Context]):
    t = time.perf_counter()
    op, detail = refine_op(state["text"], state.get("airlines", []))
    result = refine(find_target(state.get("last_results"), op), op, detail)
    return {"results": [result], "timings": {"refiner": time.perf_counter() - t}}
