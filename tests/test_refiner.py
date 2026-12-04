"""UNIT TESTS - the Refiner (src/pipeline/refiner.py): "anything cheaper?", "one with a pool", "the earliest one".

Plain code on results already found: which operation the words ask for, which last result can take it, and the
filtered / sorted list. No model, no LLM.
"""
import pytest

from src.pipeline.refiner import apply_op, find_target, refine, refine_op

from test_supervisor_checks import HOTEL_RESULT

FLIGHTS = [{"airline": "Transavia", "departure": "19:40", "price_tnd": 415, "checked_bag_kg": 0, "stops": 0},
           {"airline": "Tunisair", "departure": "07:15", "price_tnd": 555, "checked_bag_kg": 23, "stops": 0},
           {"airline": "Turkish Airlines", "departure": "11:05", "price_tnd": 480, "checked_bag_kg": 23, "stops": 1}]
FLIGHT_RESULT = {"topic": "flight_search", "tool": "search_flights",
                 "arguments": {"origin": "Tunis", "destination": "Paris", "date": "2026-11-27"}, "defaults_used": {},
                 "data": {"origin": "Tunis", "destination": "Paris", "found": True, "flights": FLIGHTS}}


@pytest.mark.parametrize("text, op, detail", [
    ("anything cheaper?", "cheaper", None), ("quelque chose de moins cher ?", "cheaper", None),
    ("which one has the best reviews?", "best_rated", None), ("le mieux noté ?", "best_rated", None),
    ("plutôt un 4 étoiles", "more_stars", 4), ("something more luxurious", "more_stars", None),
    ("il y en a un avec piscine ?", "facility", "pool"), ("one with breakfast included", "facility", "breakfast_included"),
    ("lequel part le plus tôt ?", "earlier", None), ("a later one?", "later", None),
    ("I need one with a checked bag included", "with_bag", None), ("un vol direct ?", "direct", None),
    ("what's the weather like?", None, None),
])
def test_refine_op_reads_the_wish(text, op, detail):
    assert refine_op(text) == (op, detail)


def test_an_airline_named_in_the_message_filters_by_airline():
    assert refine_op("only tunisair please", airlines=["Tunisair"]) == ("airline", "Tunisair")


def test_find_target_takes_the_result_that_can_take_the_operation():
    assert find_target([HOTEL_RESULT, FLIGHT_RESULT], "facility") is HOTEL_RESULT     # hotels have facilities
    assert find_target([HOTEL_RESULT, FLIGHT_RESULT], "with_bag") is FLIGHT_RESULT
    assert find_target([HOTEL_RESULT], "earlier") is None                              # hotels have no departure
    assert find_target([], "cheaper") is None


def test_flight_operations():
    assert [f["departure"] for f in apply_op("flights", FLIGHTS, "earlier", None)[0]] == ["07:15", "11:05", "19:40"]
    assert [f["airline"] for f in apply_op("flights", FLIGHTS, "with_bag", None)[0]] == ["Tunisair", "Turkish Airlines"]
    assert [f["airline"] for f in apply_op("flights", FLIGHTS, "direct", None)[0]] == ["Transavia", "Tunisair"]


def test_refined_result_keeps_the_request_and_says_what_was_done():
    r = refine(HOTEL_RESULT, "facility", "pool")
    assert r["tool"] == "refine" and r["topic"] == "hotel_search"
    assert r["arguments"] == {**HOTEL_RESULT["arguments"], "refine": "facility", "refine_detail": "pool"}
    assert [h["name"] for h in r["data"]["hotels"]] == ["Palm Spa"] and r["data"]["refined"]


def test_nothing_matching_is_a_not_found_result():
    r = refine(HOTEL_RESULT, "more_stars", 5)
    assert r["data"]["found"] is False and "none of the 2 results" in r["data"]["reason"]
    assert "hotels" not in r["data"]
