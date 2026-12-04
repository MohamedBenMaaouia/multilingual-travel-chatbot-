"""Stage 2 - the Supervisor: decide what KIND of message this is, then choose the route. Plain rules, no model.

It is the only writer of the memory keys `topic`, `slots`, `pending`, `conv_lang` and `misunderstood`.

    1. evidence -> values   what this message brings: "jerba" (destination) -> destination = place = Djerba
    2. the kind             Mistral's reading (`understood`, from the Conversation Understanding call) CHECKED
                            against the evidence and the memory (decide_with_llm). Mistral is good at reading the
                            conversation but can be wrong, so code has the last word:
                              - an answer to our question stays an answer           (the date we asked for is there)
                              - "small talk" / "unclear" that brings a place or date  = a follow-up / a request
                              - "off-topic" / "unclear" that the classifier is SURE about (>= 95%) = a request
                              - a "follow-up" that brings nothing and is small talk   = small talk ("merci !")
                              - "refine" needs something to refine                    (last results + an operation)
                              - "follow-up" needs a subject in memory                 (otherwise: a new request)
                              - the subject of a new request: Mistral and the classifier must agree, or the
                                classifier must be sure (>= 60%), otherwise Mistral's choice
                            If the call failed (or in "rules" mode): the previous rules A / B / C (decide_with_rules).
    3. act on the kind
         small_talk / off_topic   -> Chat agent (a short reply / the fixed refusal)
         unclear                  -> Chat agent ("what do you need?"; the 2nd time in a row: examples of requests)
         refine                   -> Refiner (re-sorts / filters the last results)
         answer / follow_up / correction / new_request / two_requests:
             new values overwrite the old ones (a correction is just an overwrite)
             doubtful place ("sousee")  -> Clarifier "which place did you mean?"
             required info missing      -> Clarifier (max 2 questions per slot, then answer with what we have)
             otherwise                  -> the expert(s): one task per request, run in parallel
"""
import re

from src.labels import SUBCAT_TO_CAT
from src.pipeline.chat_agent import is_small_talk
from src.pipeline.refiner import find_target, refine_op
from src.pipeline.state import ChatState
from src.pipeline.understanding import mask

CONFIDENT = 0.60        # classifier probability above which its subject counts on its own
SURE = 0.95             # classifier probability above which a message is a travel request even if Mistral says
                        # off-topic / unclear: reached by only 4 of the 323 off-topic TRAIN messages (1.2%); refusing a
                        # real customer is the worst error
LANG_CONFIDENT = 0.80   # lid.176 en-vs-fr confidence above which the message's language becomes the conversation's
                        # (chosen on train + val + challenge + short messages: catches 6 of the 10 mistakes there)
MAX_ASKS = 2            # questions for the same slot before giving up
HELP_AFTER = 2          # messages not understood in a row before the help message (examples of requests)
# Small words that open a reply or a correction ("non, après-demain", "yes, and in sousse?") without bringing a
# subject: they do not count as the "real word" that lets the classifier announce a new subject.
FILLER_WORDS = {"yes", "no", "and", "but", "ok", "okay", "then", "sorry", "instead", "rather", "actually",
                "oui", "non", "et", "mais", "alors", "pardon", "plutot", "plutôt", "enfin", "finalement"}

EXPERT = {"flights": "flights", "accommodation": "hotels", "destination_info": "destination",
          "budget_money": "money", "local_transport": "local_transport"}

# Minimum information to call the expert's tool. "city" = a place that is a city (our data is per city).
# Everything else has a default in the expert (origin = Tunis, date = today or timetable, nights = 1...).
REQUIRED = {
    "flight_search": ["destination"], "flight_price": ["destination"], "baggage": ["airline"],
    "hotel_search": ["city", "date"], "hotel_price": ["city", "date"], "hotel_facilities": ["city"],
    "weather": ["city"], "activities": ["city"], "visa_documents": ["place"],
    "exchange_rate": ["from_currency"], "trip_cost": ["place"], "payment_methods": ["place"],
    "car_rental": ["place"], "transfer_taxi": ["city"], "public_transport": ["city"],
}
# Subjects answered by the same tool call: "two requests" made of these are really one request
SAME_TOOL = [{"flight_search", "flight_price"}, {"hotel_search", "hotel_price"}]
PLACE_OR_DATE = ("place", "destination", "origin", "date", "checkout")


# ---------- 1. evidence -> values ----------

def new_values(state):
    """The message card -> slot values (only what this message brings)."""
    v = {}
    for p in state.get("places", []):
        if p["status"] != "ok":
            continue                                   # doubtful or unknown: handled in step 3
        if p["role"] == "origin":
            v["origin"] = p["canonical"]
        else:
            if p["role"] == "destination":
                v["destination"] = p["canonical"]
            v["place"], v["place_kind"] = p["canonical"], p["kind"]
    dates = [d["date"] for d in state.get("dates", []) if d.get("date")]
    if dates:
        v["date"] = dates[0]
    if len(dates) > 1:
        v["checkout"] = dates[1]
    for k in ("nights", "people"):
        if k in state.get("counts", {}):
            v[k] = state["counts"][k]
    cur = state.get("currencies", [])
    if cur:
        v["from_currency"] = cur[0]["code"]
        if cur[0]["amount"] is not None:
            v["amount"] = cur[0]["amount"]
    if len(cur) > 1:
        v["to_currency"] = cur[1]["code"]
    if state.get("airlines"):
        v["airline"] = state["airlines"][0]
    # "et 250 ?" after a currency question: a bare number is the new amount
    if state.get("topic") == "exchange_rate" and not cur and not dates:
        numbers = re.findall(r"\d+(?:[.,]\d+)?", state["text"])
        if len(numbers) == 1:
            v["amount"] = float(numbers[0].replace(",", "."))
    return v


def has(slots, slot):
    """Is this required information present? 'city' = a place that is a city."""
    if slot == "city":
        return slots.get("place_kind") == "city"
    return slot in slots


def answers(pending, values):
    """Does the message contain what we asked for? (may move a place to origin/destination)"""
    slot = pending["slot"]
    if slot in ("destination", "origin") and slot not in values and "place" in values:
        values[slot] = values["place"]                 # asked "where to?", user answers just "jerba"
        if slot == "origin":
            values.pop("place"), values.pop("place_kind")
    return has(values, slot)


def has_real_word(state):
    """A word of 3+ letters that is not a place, a date or a filler ("non", "and"...). The classifier is
    over-confident on messages that are only a date/place ("<DATE>" -> weather 99%): it counts only with one."""
    rest = mask(state["text"], state.get("places", []), state.get("dates", [])).replace("<LOC>", "").replace("<DATE>", "")
    return any(len(w) >= 3 and w.lower() not in FILLER_WORDS for w in re.findall(r"\w+", rest))


def conversation_language(state):
    """The first message sets it (even when unsure: there is nothing else to go on); after that, only a CONFIDENT
    detection changes it. An unsure message ("demain", "paris ?") keeps it."""
    lang = state.get("lang")
    if lang and (state.get("lang_confidence", 0) >= LANG_CONFIDENT or not state.get("conv_lang")):
        return lang
    return state.get("conv_lang") or "en"


# ---------- 2. the kind ----------

def pick_subject(llm_subject, state):
    """Subject of a new request: Mistral (sees the conversation) + the classifier (measured: 91.5% on val)."""
    sub, conf = state.get("subcategory"), state.get("sub_confidence", 0.0)
    top2 = [s for s, _ in state.get("top2") or []]
    if llm_subject and llm_subject in top2:
        return llm_subject, f"Mistral {llm_subject}, classifier agrees"
    if sub and conf >= CONFIDENT and has_real_word(state):
        return sub, f"classifier {sub} {conf:.0%}" + (f" (Mistral said {llm_subject})" if llm_subject else "")
    if llm_subject:
        return llm_subject, f"Mistral {llm_subject} (classifier unsure: {sub} {conf:.0%})"
    if sub and conf >= CONFIDENT:
        return sub, f"classifier {sub} {conf:.0%}"
    return None, f"no subject (classifier {sub} {conf:.0%})"


def decide_with_llm(u, state, values):
    """Mistral's reading, checked against the evidence and the memory -> (kind, subjects, why)."""
    topic, pending, kind, said = state.get("topic"), state.get("pending"), u["kind"], f"Mistral: {u['kind']}"
    op, _ = refine_op(state["text"], state.get("airlines", []))
    target = find_target(state.get("last_results"), op) if op else None
    place_or_date = any(k in values for k in PLACE_OR_DATE)

    if pending and kind not in ("new_request", "two_requests") and answers(pending, values):
        return "answer", [topic], f"{said}; the {pending['slot']} we asked for is in the message"
    sub, conf = state.get("subcategory"), state.get("sub_confidence", 0.0)
    if kind in ("off_topic", "unclear") and sub and conf >= SURE and has_real_word(state) \
            and not (kind == "unclear" and target):
        return "new_request", [sub], f"{said}, but the classifier is sure: {sub} {conf:.0%}"
    if kind == "off_topic":
        return "off_topic", [], said
    if kind in ("small_talk", "unclear") and values:          # "thanks! and in nabeul?": it brings a value
        kind = "follow_up" if topic else "new_request"
        said += f", but the message brings {', '.join(sorted(values))}"
    if kind == "small_talk":
        return "small_talk", [], said
    if kind == "unclear":
        if target:
            return "refine", [target["topic"]], f"{said}, but it asks to refine the last results ({op})"
        return "unclear", [], said

    # refine: an operation the last results can take, and no new place or date (that would be a new search)
    target_cat = SUBCAT_TO_CAT[target["topic"]] if target else None
    refine_ok = target and not place_or_date and not (op == "cheaper" and "amount" in values)
    if refine_ok and (kind in ("refine", "follow_up", "correction")
                      or (kind == "new_request" and u["subject"] and SUBCAT_TO_CAT[u["subject"]] == target_cat)):
        return "refine", [target["topic"]], f"{said}; refine the last results: {op}"
    if kind == "refine":
        if not (topic and values):
            return "unclear", [], f"{said}, but there is nothing to refine"
        kind = "follow_up"
        said += ", nothing to refine but new values"

    if kind == "answer":
        kind = "follow_up"                                 # not (or not only) what we asked for
    if kind in ("answer", "follow_up", "correction"):
        if not values and is_small_talk(state["text"]) and u["subject"] in (None, topic):
            return "small_talk", [], f"{said}, but it brings nothing new and is small talk"
        if topic:
            subject = topic
            if u["subject"] and u["subject"] != topic and u["subject"] in [s for s, _ in state.get("top2") or []]:
                subject = u["subject"]                     # "and the hotels there?": same place, new subject
                said += f", new subject {subject} (classifier agrees)"
            return kind, [subject], said
        kind = "new_request"                               # nothing in memory to follow up on

    if kind == "two_requests":
        s1, s2 = u["subject"], u["subject2"]
        if s1 and s2 and s1 != s2 and not any({s1, s2} <= group for group in SAME_TOOL):
            return "two_requests", [s1, s2], f"{said} {s1} + {s2}"
        kind = "new_request"

    subject, why = pick_subject(u["subject"], state)
    if subject:
        return "new_request", [subject], f"{said}; {why}"
    if topic and values:
        return "follow_up", [topic], f"{said}; {why}, but the message brings new values"
    return "unclear", [], f"{said}; {why}"


def decide_with_rules(state, values):
    """The previous design (no Mistral reading): rules A / B / C. Used if the call failed, and as the baseline."""
    topic, pending = state.get("topic"), state.get("pending")
    sub, conf = state.get("subcategory"), state.get("sub_confidence", 0.0)
    clear_new_subject = sub is not None and conf >= CONFIDENT and sub != topic and has_real_word(state)
    if pending and answers(pending, values):
        return "answer", [topic], f"rule A: answer to our question ({pending['slot']})"
    if topic and values and not clear_new_subject:
        return "follow_up", [topic], f"rule B: follow-up/correction (new: {', '.join(sorted(values))})"
    if state.get("is_travel") is False:
        kind = "small_talk" if is_small_talk(state["text"]) else "off_topic"
        return kind, [], "rule C: travel filter says OTHER"
    if conf < CONFIDENT:
        return "unclear", [], f"rule C: unclear message ({sub} only {conf:.0%})"
    return "new_request", [sub], f"rule C: new question ({sub} {conf:.0%})"


# ---------- 3. act on the kind ----------

def missing_info(topic, slots):
    return next((s for s in REQUIRED[topic] if not has(slots, s)), None)


def supervisor_node(state: ChatState):
    conv_lang = conversation_language(state)
    values = new_values(state)
    u = state.get("understood")
    kind, subjects, why = decide_with_llm(u, state, values) if u else decide_with_rules(state, values)
    misunderstood = state.get("misunderstood") or 0
    out = {"conv_lang": conv_lang}

    if kind in ("small_talk", "off_topic"):
        return {**out, "route": "chat", "chat_kind": kind, "route_reason": f"{kind} ({why}) -> chat"}
    if kind == "unclear":
        misunderstood += 1
        chat_kind = "help" if misunderstood >= HELP_AFTER else "unclear"
        return {**out, "route": "chat", "chat_kind": chat_kind, "misunderstood": misunderstood,
                "route_reason": f"unclear ({why}) -> chat ({chat_kind})"}
    out["misunderstood"] = 0
    if kind == "refine":
        return {**out, "route": "refine", "topic": subjects[0], "pending": None,
                "route_reason": f"refine ({why}) -> refiner"}

    # answer / follow_up / correction / new_request / two_requests
    topic, pending = state.get("topic"), state.get("pending")
    if kind == "answer" or (subjects[0] != topic and kind in ("new_request", "two_requests")):
        pending = None                                   # answered, or a new subject: forget the old question
    if any(t in ("flight_search", "flight_price") for t in subjects) and "place" in values \
            and "destination" not in values and "origin" not in values:
        values["destination"] = values["place"]         # "vol paris": a lone place is where they fly to
    slots = {**(state.get("slots") or {}), **values}     # new values overwrite the old ones
    reason = f"{kind} ({why})"
    out.update({"topic": subjects[0], "slots": slots})

    # a doubtful place -> ask which one
    airline_words = {a.lower() for a in state.get("airlines", [])}      # "tunisair" is an airline, not "Tunis?"
    doubtful = [p for p in state.get("places", [])
                if p["status"] == "ask" and p["text"].lower() not in airline_words]
    if doubtful:
        p = doubtful[0]
        slot = "origin" if p["role"] == "origin" else "destination" if p["role"] == "destination" else "place"
        return {**out, "route": "clarifier", "route_reason": f"{reason} -> doubtful place '{p['text']}'",
                "pending": {"slot": slot, "times_asked": 1, "doubtful": p["text"]}}

    # required information missing -> ask (max 2 times per slot); the main request first
    tasks = [{"topic": t, "slots": slots} for t in subjects]
    missing = missing_info(tasks[0]["topic"], tasks[0]["slots"])
    if missing:
        times = pending["times_asked"] if pending and pending.get("slot") == missing else 0
        if times < MAX_ASKS:
            return {**out, "route": "clarifier", "route_reason": f"{reason} -> missing {missing}",
                    "pending": {"slot": missing, "times_asked": times + 1}}
        reason += f" -> still no {missing} after {MAX_ASKS} questions, answer with what we have"

    # two requests: if the second one misses information, answer the first and ask for it afterwards
    ask_after, pending = None, None
    if len(tasks) > 1:
        missing2 = missing_info(tasks[1]["topic"], tasks[1]["slots"])
        if missing2:
            ask_after = missing2
            pending = {"slot": missing2, "times_asked": 1}
            out["topic"] = tasks[1]["topic"]             # the user's answer will complete the second request
            reason += f" -> {tasks[1]['topic']} misses {missing2}: ask after the answer"
            tasks = tasks[:1]
    route = "+".join(EXPERT[SUBCAT_TO_CAT[t["topic"]]] for t in tasks)
    return {**out, "route": route, "tasks": tasks, "ask_after": ask_after, "pending": pending,
            "route_reason": f"{reason} -> {route}"}
