"""UNIT TESTS - the rules around the NER model (src/ner/rules.py).

The NER model says WHERE the places and dates are; these rules say WHAT they mean (canonical place, ISO date...).
The NER model is NOT used here: when a test needs entities, it writes them by hand, so the file runs in seconds
and a failure points at the rules, not at the model.
"""
import pytest

from src.ner.rules import (extract_slots, find_airlines, find_counts, find_country_words, find_currencies,
                           normalize_date, normalize_place)

from conftest import TODAY      # Wednesday 25 November 2026


# ---------- places ----------

@pytest.mark.parametrize("text, canonical, kind", [         # parametrize = the same test run once per line
    ("Djerba", "Djerba", "city"),
    ("jerba", "Djerba", "city"),
    ("tunis", "Tunis", "city"),
    ("france", "France", "country"),
    ("italie", "Italy", "country"),                           # French name of the country
    ("l'europe", "Schengen area", "region"),                  # the article is removed
    ("le golfe", "Gulf", "region"),
    ("gulf countries", "Gulf", "region"),
])
def test_known_place_spellings(text, canonical, kind):
    p = normalize_place(text)
    assert (p["canonical"], p["kind"], p["status"]) == (canonical, kind, "ok")


@pytest.mark.parametrize("text, guess", [("frnace", "France"), ("sousee", "Sousse")])
def test_close_typo_is_asked_not_guessed(text, guess):
    p = normalize_place(text)                                  # similarity 0.80-0.85: ask the user
    assert p["status"] == "ask" and p["canonical"] == guess


def test_clear_typo_is_accepted():
    assert normalize_place("hamamet")["canonical"] == "Hammamet"   # similarity >= 0.85


def test_la_marsa_is_not_confused_with_marseille():
    assert normalize_place("la marsa")["status"] == "unknown"   # 0.77 < 0.80: not even asked


def test_unknown_place():
    assert normalize_place("xyzabc") == {"canonical": None, "kind": None, "score": 0.38, "status": "unknown"}


def test_country_safety_net_finds_country_and_region_words():
    assert find_country_words("visa process to europe")[0]["canonical"] == "Schengen area"
    assert find_country_words("quel visa pour la turquie ?")[0]["canonical"] == "Turkey"


def test_country_safety_net_skips_airline_names():
    assert find_country_words("flying air france to paris") == []
    assert find_country_words("qatar airways") == []


# ---------- dates (today = Wednesday 25 November 2026) ----------

@pytest.mark.parametrize("text, iso, how", [
    ("tomorrow", "2026-11-26", "lexicon"),
    ("the day after tomorrow", "2026-11-27", "lexicon"),
    ("après-demain", "2026-11-27", "lexicon"),
    ("demain matin", "2026-11-26", "lexicon"),               # time of day is dropped
    ("next friday", "2026-11-27", "lexicon"),
    ("vendredi", "2026-11-27", "lexicon"),                    # a bare weekday = the next one
    ("in 3 days", "2026-11-28", "rule"),
    ("dans trois jours", "2026-11-28", "rule"),
    ("fin avril", "2027-04-25", "rule"),                      # April has passed this year -> next year
    ("late april", "2027-04-25", "rule"),
    ("christmas", "2026-12-25", "rule"),
    ("le 5", "2026-12-05", "rule"),                           # the 5th has passed this month -> next month
    ("the 30th", "2026-11-30", "rule"),
    ("this week", "2026-11-25", "rule"),
    ("tomorow", "2026-11-26", "fuzzy"),                       # typo
])
def test_dates_become_iso(text, iso, how):
    d = normalize_date(text, TODAY)
    assert (d["date"], d["how"]) == (iso, how)


@pytest.mark.parametrize("text", ["ramadan", "blabla"])
def test_unknown_dates_are_not_guessed(text):
    assert normalize_date(text, TODAY) is None                # Ramadan moves every year: the bot asks


# ---------- currencies, counts, airlines ----------

def test_exchange_question_gives_from_and_to_currency_with_amount():
    cur = find_currencies("how much is 200 euros in dinars?")
    assert [(c["code"], c["amount"]) for c in cur] == [("EUR", 200.0), ("TND", None)]


def test_currency_typo_and_multi_word_name():
    cur = find_currencies("Je veux changer 500 eurooo en dinars tunisiens")
    assert [c["code"] for c in cur] == ["EUR", "TND"] and cur[0]["amount"] == 500.0


def test_ambiguous_dollar_follows_the_country_of_the_place():
    assert find_currencies("100 dollars")[0]["code"] == "USD"
    assert find_currencies("hotel in Montreal around 200 dollars", ["Canada"])[0]["code"] == "CAD"


def test_amount_written_in_words():
    assert find_currencies("deux dinars")[0]["amount"] == 2


@pytest.mark.parametrize("text, counts", [
    ("3 nuits", {"nights": 3}),
    ("deux personnes", {"people": 2}),
    ("2 people and 5 nights", {"people": 2, "nights": 5}),
    ("my bag is 25 kg", {"kg": 25}),
    ("we are 4", {"people": 4}),                              # the number ends the message (bug fixed)
    ("on est 3", {"people": 3}),                              # two-word phrases (bug fixed)
    ("we are three, hotel in sousse", {"people": 3}),
])
def test_counts(text, counts):
    assert find_counts(text) == counts


def test_airlines_with_typo_and_two_airlines():
    assert find_airlines("baggage allowance with tunisaire") == ["Tunisair"]
    assert find_airlines("nouvelair or tunisair") == ["Nouvelair", "Tunisair"]


# ---------- everything together, with hand-written NER entities ----------

def entities(text, locs=(), dates=()):
    """Build the NER output by hand: [{text, label, start, end}]."""
    out = []
    for word, label in [(w, "LOC") for w in locs] + [(w, "DATE") for w in dates]:
        start = text.index(word)
        out.append({"text": word, "label": label, "start": start, "end": start + len(word)})
    return out


def test_extract_slots_full_request():
    text = "billet de tunis à jerba après-demain pour 2 personnes, 300 dt"
    s = extract_slots(text, TODAY, entities(text, locs=["tunis", "jerba"], dates=["après-demain"]))
    assert [(p["canonical"], p["role"]) for p in s["places"]] == [("Tunis", "origin"), ("Djerba", "destination")]
    assert s["dates"][0]["date"] == "2026-11-27"
    assert s["counts"] == {"people": 2}
    assert [(c["code"], c["amount"]) for c in s["currencies"]] == [("TND", 300.0)]
    assert s["to_confirm"] == []


def test_extract_slots_keyword_style_two_places_origin_then_destination():
    text = "vol tunis paris"
    s = extract_slots(text, TODAY, entities(text, locs=["tunis", "paris"]))
    assert [p["role"] for p in s["places"]] == ["origin", "destination"]


@pytest.mark.parametrize("text, joined, expected", [
    ("flight tunis paris tomorrow", "tunis paris", [("tunis", "Tunis", "origin"), ("paris", "Paris", "destination")]),
    ("flight jrba paris", "jrba paris", [("jrba", "Djerba", "origin"), ("paris", "Paris", "destination")]),  # typo
    ("train sfax gabes", "sfax gabes", [("sfax", "Sfax", "origin"), ("gabes", "Gabes", "destination")]),
])
def test_two_places_joined_by_the_ner_are_split(text, joined, expected):
    # the NER sometimes returns two side-by-side places as ONE entity (few such examples in train)
    s = extract_slots(text, TODAY, entities(text, locs=[joined]))
    assert [(p["text"], p["canonical"], p["role"]) for p in s["places"]] == expected
    assert all(text[p["start"]:p["start"] + len(p["text"])] == p["text"] for p in s["places"])   # offsets right
    assert s["to_confirm"] == []


@pytest.mark.parametrize("place, canonical, status", [
    ("new york", "New York", "ok"),          # a known place as a whole is never cut
    ("ain draham", "Ain Draham", "ok"),
    ("la marsa", None, "unknown"),           # "la" is not a place: no split, stays unknown
    ("hammamet sud", "Hammamet", "ask"),     # "sud" is not a place: no split, still asked
])
def test_multi_word_places_that_must_not_be_split(place, canonical, status):
    text = f"hotel in {place}"
    s = extract_slots(text, TODAY, entities(text, locs=[place]))
    assert [(p["text"], p["canonical"], p["status"]) for p in s["places"]] == [(place, canonical, status)]


def test_extract_slots_country_found_by_the_safety_net_when_ner_finds_nothing():
    s = extract_slots("visa process to europe", TODAY, entities=[])
    assert s["places"][0]["canonical"] == "Schengen area" and s["places"][0]["kind"] == "region"


def test_extract_slots_relative_date_found_by_the_safety_net():
    s = extract_slots("un bateau dans 3 jours ?", TODAY, entities=[])
    assert s["dates"][0]["date"] == "2026-11-28"


def test_extract_slots_doubtful_place_goes_to_to_confirm():
    text = "I want to go to sousee"
    s = extract_slots(text, TODAY, entities(text, locs=["sousee"]))
    assert s["to_confirm"] == ["sousee"]


def test_a_text_with_nothing_similar_is_unknown_not_a_crash():
    assert normalize_place("10")["status"] == "unknown"           # used to crash (no candidate at all)


@pytest.mark.parametrize("text, dates", [
    ("hôtels à Monastir du 10 au 12 décembre", ["2026-12-10", "2026-12-12"]),   # "10" alone used to be October 2027
    ("du 20 au 23 décembre à djerba", ["2026-12-20", "2026-12-23"]),
    ("hotel in sousse from the 3rd to december 6", ["2026-12-03", "2026-12-06"]),
])
def test_date_range_start_takes_the_month_of_the_end(text, dates):
    assert [d["date"] for d in extract_slots(text, today=TODAY)["dates"]] == dates
