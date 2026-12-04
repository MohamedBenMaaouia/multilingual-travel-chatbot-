"""UNIT TESTS - the Supervisor WITH Mistral's reading (`understood`), and the checks it makes on it.

Mistral's answer is written BY HAND in each card (no LLM is called), so each test fixes exactly what "Mistral said"
and checks what the Supervisor does with it: follow it when the evidence agrees, overrule it when it does not.
"""
from src.pipeline.supervisor import supervisor_node

from test_supervisor import card, date_, place


def said(kind, subject=None, subject2=None):
    return {"kind": kind, "subject": subject, "subject2": subject2, "raw": "", "seconds": 0.0}


HOTELS = [{"name": "Dar Nour", "stars": 3, "price_per_night_tnd": 145, "total_tnd": 145, "board": "bed_and_breakfast",
           "facilities": ["wifi"], "rating": 6.3},
          {"name": "Palm Spa", "stars": 4, "price_per_night_tnd": 230, "total_tnd": 230, "board": "half_board",
           "facilities": ["wifi", "pool", "spa"], "rating": 8.4}]
HOTEL_RESULT = {"topic": "hotel_search", "tool": "search_hotels",
                "arguments": {"city": "Hammamet", "checkin": "2026-11-27", "checkout": "2026-11-28"},
                "defaults_used": {"nights": 1},
                "data": {"city": "Hammamet", "found": True, "hotels": HOTELS}}
HOTEL_MEMORY = {"topic": "hotel_search", "slots": {"place": "Hammamet", "place_kind": "city", "date": "2026-11-27"},
                "last_results": [HOTEL_RESULT]}
WEATHER_MEMORY = {"topic": "weather", "slots": {"place": "Sfax", "place_kind": "city", "date": "2026-11-26"}}


# ---------- Mistral is followed when the evidence agrees ----------

def test_follow_up_keeps_the_subject_and_takes_the_new_city():
    t = "and in gabes?"
    out = supervisor_node(card(t, places=[place("gabes", t, "Gabes")], sub="activities", conf=0.5,
                               understood=said("follow_up", "weather"), **WEATHER_MEMORY))
    assert out["route"] == "destination" and out["topic"] == "weather"
    assert out["tasks"] == [{"topic": "weather", "slots": {"place": "Gabes", "place_kind": "city",
                                                            "date": "2026-11-26"}}]


def test_off_topic_with_a_city_is_refused_and_the_memory_is_untouched():
    # the previous rules took it for a weather follow-up (a topic in memory + a place = rule B)
    t = "give me a good recipe from sfax"
    out = supervisor_node(card(t, places=[place("sfax", t, "Sfax", role="origin")], sub="activities", conf=0.8,
                               understood=said("off_topic"), **WEATHER_MEMORY))
    assert out["route"] == "chat" and out["chat_kind"] == "off_topic"
    assert "topic" not in out and "slots" not in out


def test_two_requests_make_two_tasks_for_two_experts():
    t = "I need a flight to paris on friday and a hotel there"
    out = supervisor_node(card(t, places=[place("paris", t, "Paris", role="destination")],
                               dates=[date_("friday", "2026-11-27")], sub="flight_search", conf=0.9,
                               understood=said("two_requests", "flight_search", "hotel_search")))
    assert out["route"] == "flights+hotels"
    assert [task["topic"] for task in out["tasks"]] == ["flight_search", "hotel_search"]
    assert out["tasks"][1]["slots"]["place"] == "Paris" and out["ask_after"] is None


def test_second_request_missing_information_is_asked_after_the_first_answer():
    t = "weather in rome and a hotel there"                       # no date: the hotel needs one
    out = supervisor_node(card(t, places=[place("rome", t, "Rome")], sub="weather", conf=0.9,
                               understood=said("two_requests", "weather", "hotel_search")))
    assert out["route"] == "destination" and [task["topic"] for task in out["tasks"]] == ["weather"]
    assert out["ask_after"] == "date" and out["pending"] == {"slot": "date", "times_asked": 1}
    assert out["topic"] == "hotel_search"                         # the user's answer will complete the hotel request


def test_two_requests_answered_by_the_same_tool_are_one_request():
    t = "flights to paris and their prices"
    out = supervisor_node(card(t, places=[place("paris", t, "Paris", role="destination")], sub="flight_search",
                               conf=0.9, understood=said("two_requests", "flight_search", "flight_price")))
    assert out["route"] == "flights" and len(out["tasks"]) == 1


def test_refine_goes_to_the_refiner_when_there_is_something_to_refine():
    out = supervisor_node(card("anything cheaper?", sub="hotel_price", conf=0.7, understood=said("refine", "hotel_search"),
                               **HOTEL_MEMORY))
    assert out["route"] == "refine" and out["topic"] == "hotel_search"


def test_a_refine_message_is_recognised_even_if_mistral_calls_it_a_follow_up():
    out = supervisor_node(card("one with a pool?", sub="hotel_facilities", conf=0.8,
                               understood=said("follow_up", "hotel_search"), **HOTEL_MEMORY))
    assert out["route"] == "refine"


def test_refine_without_previous_results_is_unclear():
    out = supervisor_node(card("anything cheaper?", sub="hotel_price", conf=0.7, understood=said("refine", "hotel_search")))
    assert out["route"] == "chat" and out["chat_kind"] == "unclear"


def test_cheaper_with_an_amount_is_a_new_search_with_a_budget():
    t = "moins de 200 dinars ?"
    out = supervisor_node(card(t, currencies=[{"code": "TND", "text": "dinars", "amount": 200.0}], sub="hotel_price",
                               conf=0.6, lang="fr", understood=said("refine", "hotel_search"), **HOTEL_MEMORY))
    assert out["route"] == "hotels" and out["tasks"][0]["slots"]["amount"] == 200.0


def test_new_subject_about_the_same_place():
    out = supervisor_node(card("et pour les hôtels là-bas ?", sub="hotel_search", conf=0.95, lang="fr",
                               top2=[("hotel_search", 0.95), ("hotel_price", 0.03)],
                               understood=said("follow_up", "hotel_search"), **WEATHER_MEMORY))
    assert out["topic"] == "hotel_search" and out["route"] == "hotels"
    assert out["tasks"][0]["slots"]["place"] == "Sfax" and out["tasks"][0]["slots"]["date"] == "2026-11-26"


def test_bare_amount_after_a_currency_question():
    out = supervisor_node(card("et 250 ?", sub="exchange_rate", conf=0.5, lang="fr",
                               understood=said("follow_up", "exchange_rate"), topic="exchange_rate",
                               slots={"from_currency": "EUR", "amount": 100.0}))
    assert out["route"] == "money" and out["tasks"][0]["slots"]["amount"] == 250.0


# ---------- Mistral is overruled when the evidence disagrees ----------

def test_the_answer_to_our_question_wins_even_if_mistral_says_off_topic():
    out = supervisor_node(card("tomorrow", dates=[date_("tomorrow", "2026-11-26")], sub="weather", conf=0.99,
                               understood=said("off_topic"), topic="hotel_search",
                               slots={"place": "Djerba", "place_kind": "city"}, pending={"slot": "date", "times_asked": 1}))
    assert out["route"] == "hotels" and out["route_reason"].startswith("answer")


def test_small_talk_that_brings_a_place_is_a_follow_up():
    t = "thanks! and in nabeul?"
    out = supervisor_node(card(t, places=[place("nabeul", t, "Nabeul")], sub="weather", conf=0.5,
                               understood=said("small_talk"), **WEATHER_MEMORY))
    assert out["route"] == "destination" and out["tasks"][0]["slots"]["place"] == "Nabeul"


def test_a_confident_classifier_wins_when_mistral_disagrees():
    t = "do I need a visa for italy?"
    out = supervisor_node(card(t, places=[place("italy", t, "Italy", kind="country")], sub="visa_documents",
                               conf=0.97, understood=said("new_request", "payment_methods")))
    assert out["topic"] == "visa_documents"


def test_mistral_wins_when_the_classifier_is_unsure():
    t = "where can I eat traditional food in bizerte?"
    out = supervisor_node(card(t, places=[place("bizerte", t, "Bizerte")], sub="hotel_facilities", conf=0.45,
                               understood=said("new_request", "activities")))
    assert out["topic"] == "activities" and out["route"] == "destination"


def test_a_follow_up_with_nothing_in_memory_is_a_new_request():
    t = "and in sousse?"
    out = supervisor_node(card(t, places=[place("sousse", t, "Sousse")], sub="weather", conf=0.8,
                               understood=said("follow_up", "weather")))
    assert out["topic"] == "weather" and out["route"] == "destination"


def test_mistral_cannot_switch_the_subject_of_a_follow_up_alone():
    # "and in tozeur?" after a weather question: Mistral says activities, the classifier does not agree
    t = "and in tozeur?"
    out = supervisor_node(card(t, places=[place("tozeur", t, "Tozeur")], sub="weather", conf=0.9,
                               top2=[("weather", 0.9), ("trip_cost", 0.05)],
                               understood=said("follow_up", "activities"), **WEATHER_MEMORY))
    assert out["topic"] == "weather"


# ---------- not understood ----------

def test_the_second_unclear_message_in_a_row_gets_the_help_message():
    out = supervisor_node(card("hmm", understood=said("unclear")))
    assert out["chat_kind"] == "unclear" and out["misunderstood"] == 1
    out = supervisor_node(card("the thing", understood=said("unclear"), misunderstood=1))
    assert out["chat_kind"] == "help" and out["misunderstood"] == 2


def test_an_understood_request_resets_the_counter():
    t = "weather in jerba"
    out = supervisor_node(card(t, places=[place("jerba", t, "Djerba")], sub="weather", conf=0.99,
                               understood=said("new_request", "weather"), misunderstood=1))
    assert out["misunderstood"] == 0


def test_small_talk_goes_to_chat_and_keeps_the_memory():
    out = supervisor_node(card("merci beaucoup", sub="hotel_price", conf=0.5, lang="fr",
                               understood=said("small_talk"), **WEATHER_MEMORY))
    assert out["route"] == "chat" and out["chat_kind"] == "small_talk" and "topic" not in out


def test_a_travel_question_the_classifier_is_sure_about_is_not_refused():
    # Mistral sometimes reads a transport / payment / baggage question as off-topic; the classifier is >= 95% sure
    t = "what about buses in tunis?"
    out = supervisor_node(card(t, places=[place("tunis", t, "Tunis")], sub="public_transport", conf=0.99,
                               understood=said("off_topic")))
    assert out["topic"] == "public_transport" and out["route"] == "local_transport"


def test_a_real_off_topic_message_stays_refused():
    t = "give me a good recipe from sfax"                         # the classifier is only 41% sure
    out = supervisor_node(card(t, places=[place("sfax", t, "Sfax", role="origin")], sub="activities", conf=0.41,
                               understood=said("off_topic"), **WEATHER_MEMORY))
    assert out["chat_kind"] == "off_topic"


def test_thanks_read_as_an_answer_is_small_talk():
    # Mistral said "answer" to "merci beaucoup !" after a flight answer: it used to search the flights again
    out = supervisor_node(card("merci beaucoup !", sub="hotel_search", conf=0.26, lang="fr",
                               understood=said("answer"), topic="flight_search", slots={"destination": "Rome"}))
    assert out["route"] == "chat" and out["chat_kind"] == "small_talk"


def test_an_answer_when_we_asked_nothing_but_with_a_new_date_is_a_follow_up():
    t = "saturday"
    out = supervisor_node(card(t, dates=[date_("saturday", "2026-11-28")], sub="hotel_search", conf=0.5,
                               understood=said("answer", "hotel_search"), **HOTEL_MEMORY))
    assert out["route"] == "hotels" and out["tasks"][0]["slots"]["date"] == "2026-11-28"
