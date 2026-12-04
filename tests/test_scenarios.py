"""SCENARIO TESTS (integration) - whole conversations through the REAL graph.

Everything is real (lid.176, NER + rules, classifier, Mistral's Conversation Understanding call, Supervisor,
experts, Refiner, memory) EXCEPT the answer writing (Chat agent + Responder), replaced by an instant fake (fixture
`fake_llm` in conftest.py): these tests check that the bot UNDERSTANDS and ROUTES correctly turn after turn (route,
topic, slots, pending, history), not the wording of the answers. That keeps them stable (temperature 0) and takes
~2-3 s per message (the understanding call).

They need Ollama (the understanding call): without it they are skipped.
The full measurement on 42 conversations is src/pipeline/evaluate_conversations.py.
"""
import pytest

from src.pipeline.graph import build_graph
from src.pipeline.state import Context, new_turn

from conftest import TODAY      # Wednesday 25 November 2026: tomorrow = 26, the day after tomorrow = 27


class Conversation:
    """One conversation = one thread_id in the graph's memory."""

    def __init__(self, app, name):
        self.app, self.config = app, {"configurable": {"thread_id": name}}

    def say(self, text):
        return self.app.invoke(new_turn(text), self.config, context=Context(today=TODAY))


@pytest.fixture
def app(ollama, fake_llm):
    return build_graph()                 # a new graph = a new, empty memory for every test


@pytest.fixture
def chat(app):
    return Conversation(app, "test")


def test_missing_date_is_asked_then_the_answer_fills_it(chat):
    s = chat.say("je cherche un hôtel à jerba")
    assert s["route"] == "clarifier" and s["reply"] == "Pour quelle date ?"
    assert s["pending"] == {"slot": "date", "times_asked": 1}
    s = chat.say("demain")                                         # Mistral sees the question it answers
    assert s["route"] == "hotels" and s["route_reason"].startswith("answer")
    assert s["slots"]["place"] == "Djerba" and s["slots"]["date"] == "2026-11-26"
    assert s["result"]["tool"] == "search_hotels" and s["pending"] is None


def test_flight_without_date_gives_the_timetable_then_a_date_follows_up(chat):
    s = chat.say("I need a plane ticket to paris")
    assert s["route"] == "flights" and "timetable" in s["result"]["data"]
    assert s["result"]["defaults_used"]["origin"] == "Tunis"
    s = chat.say("tomorrow")
    assert s["route"] == "flights" and s["route_reason"].startswith(("follow_up", "correction"))
    assert s["result"]["arguments"]["date"] == "2026-11-26"


def test_correction_changes_only_the_date(chat):
    chat.say("flight tunis paris tomorrow")
    s = chat.say("no, the day after tomorrow")
    assert s["route"] == "flights"
    assert s["slots"]["origin"] == "Tunis" and s["slots"]["destination"] == "Paris"
    assert s["slots"]["date"] == "2026-11-27"


def test_correction_starting_with_non_changes_only_the_date(chat):
    # bug fixed: "non" (3 letters) counted as a real word, so the classifier's guess became a new subject
    chat.say("vol tunis paris demain")
    s = chat.say("non, après-demain")
    assert s["route"] == "flights" and s["slots"]["date"] == "2026-11-27"


def test_follow_up_with_another_city_keeps_the_question(chat):
    s = chat.say("what's the weather in jerba tomorrow?")
    assert s["route"] == "destination" and s["topic"] == "weather"
    s = chat.say("and in sousse?")
    assert s["topic"] == "weather" and s["slots"]["place"] == "Sousse"
    assert s["result"]["arguments"] == {"city": "Sousse", "date": "2026-11-26"}


def test_new_subject_replaces_the_old_one(chat):
    chat.say("vol tunis paris demain")
    s = chat.say("quel visa faut-il pour la France ?")
    assert s["topic"] == "visa_documents" and s["route"] == "destination"
    assert s["result"]["arguments"] == {"destination": "France"}


def test_thanks_go_to_the_chat_agent_and_keep_the_memory(chat):
    chat.say("quel temps fait-il à Djerba demain ?")
    s = chat.say("merci beaucoup")
    assert s["route"] == "chat"
    assert s["topic"] == "weather" and s["slots"]["place"] == "Djerba"      # still remembered for a follow-up
    assert s["conv_lang"] == "fr"


def test_weather_in_a_country_asks_for_the_city(chat):
    s = chat.say("what's the weather like in France?")
    assert s["route"] == "clarifier" and s["reply"] == "Which city?"
    s = chat.say("paris")
    assert s["route"] == "destination" and s["result"]["arguments"]["city"] == "Paris"
    assert s["conv_lang"] == "en"                                           # one word does not change the language


def test_off_topic_goes_to_chat(chat):
    s = chat.say("give me a recipe for chocolate cake")
    assert s["route"] == "chat" and s.get("topic") is None


def test_country_word_found_without_the_ner(chat):
    s = chat.say("quels papiers pour un visa pour l'Europe ?")
    assert s["route"] == "destination"
    assert s["result"]["data"]["region"] == "Schengen area"


def test_exchange_rate_with_amount(chat):
    s = chat.say("combien valent 200 euros en dinars ?")
    assert s["route"] == "money"
    assert s["result"]["arguments"] == {"from_currency": "EUR", "to_currency": "TND", "amount": 200.0}
    assert s["result"]["data"]["converted"] == 680.0


def test_english_currency_conversion_passes_the_travel_filter(chat):
    # was a known failure (refused as OTHER); fixed by an English currency few-shot example from train
    s = chat.say("how much is 200 euros in dinars?")
    assert s["route"] == "money"


def test_history_has_one_line_per_message(chat):
    chat.say("I need a hotel in jerba")
    s = chat.say("tomorrow")
    assert [h["role"] for h in s["history"]] == ["user", "bot", "user", "bot"]


def test_an_unsure_short_answer_keeps_the_conversation_language(chat):
    chat.say("je cherche un hôtel à jerba")
    s = chat.say("demain")                               # lid.176 leans English on "demain" (0.69): unsure
    assert s["lang"] == "en" and s["lang_confidence"] < 0.80
    assert s["conv_lang"] == "fr"                        # the conversation stays in French


def test_two_conversations_have_separate_memories(app):
    a, b = Conversation(app, "user-a"), Conversation(app, "user-b")
    a.say("I need a hotel in jerba")
    s = b.say("tomorrow")                                # B never talked about a hotel: nothing is waiting
    assert s.get("topic") != "hotel_search" and s["route"] != "hotels"


def test_the_responder_receives_the_conversation_defaults_and_data(chat, fake_llm):
    chat.say("flights to paris on friday?")
    request = fake_llm[-1][-1]["content"]                # last prompt sent to the (fake) Responder
    assert "Latest message: flights to paris on friday?" in request
    assert 'DEFAULTS: {"origin": "Tunis"}' in request and '"destination": "Paris"' in request


# ---------- what the previous design could not do (it is measured on 42 conversations by evaluate_conversations) ----

def test_anything_cheaper_refines_the_last_results(chat):
    chat.say("hotels in sousse from december 5 for 3 nights")
    s = chat.say("anything cheaper?")
    assert s["route"] == "refine" and s["result"]["arguments"]["refine"] == "cheaper"
    assert s["result"]["arguments"]["city"] == "Sousse"                    # the same search, re-sorted


def test_one_with_a_pool_keeps_only_hotels_with_a_pool(chat):
    chat.say("un hôtel à djerba pour demain")
    s = chat.say("il y en a un avec piscine ?")
    assert s["route"] == "refine"
    assert all("pool" in h["facilities"] for h in s["result"]["data"]["hotels"])


def test_two_requests_in_one_message_run_two_experts(chat):
    s = chat.say("I need a flight to paris on friday and a hotel there")
    assert sorted(r["topic"] for r in s["results"]) == ["flight_search", "hotel_search"]
    assert {r["tool"] for r in s["results"]} == {"search_flights", "search_hotels"}


def test_off_topic_with_a_city_is_refused_then_the_old_subject_continues(chat):
    chat.say("weather in sfax tomorrow?")
    s = chat.say("give me a good recipe from sfax")
    assert s["route"] == "chat" and s["chat_kind"] == "off_topic"
    s = chat.say("and in gabes?")
    assert s["topic"] == "weather" and s["result"]["arguments"]["city"] == "Gabes"


def test_correction_of_the_number_of_nights(chat):
    chat.say("un hôtel à Mahdia à partir de vendredi pour 2 nuits")
    s = chat.say("non, 4 nuits")
    assert s["route"] == "hotels" and s["result"]["arguments"]["checkout"] == "2026-12-01"


def test_two_misunderstood_messages_get_the_help_message(chat):
    s = chat.say("hmm")
    assert s["chat_kind"] == "unclear"
    s = chat.say("the thing from before")
    assert s["chat_kind"] == "help"
