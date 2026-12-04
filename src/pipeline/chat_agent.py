"""Stage 3 - the Chat agent: everything that is not a travel request.

Greetings, thanks, off-topic questions, and messages the Supervisor found unclear. The Supervisor says which one
in `chat_kind`:

    small_talk   greeting / thanks / goodbye: Mistral writes a short friendly reply (streamed)
    unclear      Mistral asks what they need for their trip (streamed)
    help         the 2nd message in a row not understood: a FIXED message with examples of what the bot can do,
                 so the user is not stuck in a loop of "I didn't understand"
    off_topic    a FIXED polite refusal, no LLM. Mistral 7B sometimes wrote "I can only help with travel" and then
                 answered anyway (a whole couscous recipe), so the refusal must not come from it. Instant, and it
                 can never leak an answer.

is_small_talk() tells small talk from off-topic in "rules" mode (the previous design, where the travel filter only
says OTHER).
Mistral's reply is STREAMED (sent piece by piece to the app while it writes): the first words appear after ~1-3 s.
Its fallback is for FAILURES only (Ollama down, an error, or a call stuck for 60 s), never for slowness.
"""
import re
import time

from langgraph.config import get_stream_writer
from langgraph.runtime import Runtime

from src.llm.ollama_client import chat_stream
from src.pipeline.state import ChatState, Context

LANGUAGE_NAMES = {"en": "English", "fr": "French"}

CHAT_PROMPT = """You are the assistant of a travel agency chatbot. You can help with flights, hotels, local transport,
weather at a destination, things to do, visas, currency exchange, trip budgets and payment.
The user's message is NOT a travel request you can answer: {situation}
Reply in {language}, in one or two short sentences:
- greeting or thanks: answer politely and offer help with their trip;
- off-topic question: say kindly that you can only help with travel, and do NOT answer the question;
- unclear message: ask them to say what they need for their trip.
Never add a translation or anything in brackets."""

# Few-shot: solved examples shown as past turns, so Mistral copies the style
# (one greeting, one thanks, one off-topic and one unclear message in each language).
FEW_SHOT = [
    ("hello", "Hello! I'm your travel assistant. How can I help with your trip?"),
    ("merci !", "Avec plaisir ! Avez-vous une autre question pour votre voyage ?"),
    ("who won the match yesterday?", "Sorry, I can only help with travel: flights, hotels, visas, weather and more."),
    ("c'est quoi la capitale du Japon ?",
     "Désolé, je ne peux vous aider que pour vos voyages : vols, hôtels, visas, météo..."),
    ("what?", "I didn't quite understand. What would you like to know about your trip?"),
    ("quoi ?", "Je n'ai pas bien compris. Que souhaitez-vous savoir pour votre voyage ?"),
]

SITUATIONS = {
    "unclear": "it is unclear (we could not tell what the user wants).",
    "small_talk": "it is a greeting, thanks or small talk.",
}

FALLBACK = {
    "en": "I'm your travel assistant. How can I help with your trip?",
    "fr": "Je suis votre assistant de voyage. Comment puis-je vous aider pour votre voyage ?",
}

# Small talk = a short message (at most SMALL_TALK_MAX_WORDS words) with one of these words or phrases.
# Anything else the travel filter calls OTHER is an off-topic request and gets the fixed refusal.
SMALL_TALK_WORDS = {"hello", "hi", "hey", "morning", "evening", "thanks", "thank", "thx", "cheers", "bye",
                    "goodbye", "ok", "okay", "great", "perfect", "cool", "nice", "bonjour", "bonsoir", "salut",
                    "coucou", "merci", "revoir", "parfait", "super", "génial", "d'accord", "bonne", "journée",
                    "yes", "no", "please", "oui", "non", "stp", "svp", "bientôt"}
SMALL_TALK_PHRASES = ("how are you", "are you there", "who are you", "see you", "what can you do", "help me",
                      "ça va", "comment allez", "qui es-tu", "qui êtes-vous", "tu es là", "m'aider", "à plus")
SMALL_TALK_MAX_WORDS = 6

HELP = {
    "en": "I'm not sure I understand. Here are examples of what I can do:\n"
          "- \"flights from Tunis to Paris on Friday\"\n"
          "- \"a hotel in Djerba from December 5 for 3 nights\"\n"
          "- \"the weather in Tozeur in January\"\n"
          "- \"do I need a visa for Italy?\"\n"
          "- \"how much is 200 euros in dinars?\"",
    "fr": "Je ne suis pas sûr de comprendre. Voici des exemples de ce que je peux faire :\n"
          "- « vols de Tunis à Paris vendredi »\n"
          "- « un hôtel à Djerba à partir du 5 décembre pour 3 nuits »\n"
          "- « la météo à Tozeur en janvier »\n"
          "- « faut-il un visa pour l'Italie ? »\n"
          "- « combien valent 200 euros en dinars ? »",
}

REFUSAL = {
    "en": "Sorry, I can only help with travel: flights, hotels, local transport, weather, things to do, visas, "
          "currency exchange and trip budgets. How can I help with your trip?",
    "fr": "Désolé, je ne peux vous aider que pour vos voyages : vols, hôtels, transports sur place, météo, "
          "activités, visas, change et budget. Comment puis-je vous aider pour votre voyage ?",
}


def is_small_talk(text):
    """Greeting, thanks, goodbye, 'how are you?'...: a short message with a small-talk word or phrase."""
    low = text.lower().replace("’", "'")
    words = re.findall(r"[\w']+", low)
    return len(words) <= SMALL_TALK_MAX_WORDS and (bool(SMALL_TALK_WORDS & set(words))
                                                   or any(p in low for p in SMALL_TALK_PHRASES))


def chat_agent_node(state: ChatState, runtime: Runtime[Context]):
    t = time.perf_counter()
    lang = state.get("conv_lang") or "en"
    kind = state.get("chat_kind") or "small_talk"
    if kind in ("off_topic", "help"):                     # fixed texts, no LLM
        reply = (REFUSAL if kind == "off_topic" else HELP)[lang]
        return {"reply": reply, "history": [{"role": "bot", "text": reply}],
                "timings": {"chat_agent": time.perf_counter() - t}}
    situation = SITUATIONS[kind]
    # The language is always decided by the Supervisor (conv_lang), never guessed by Mistral.
    language = LANGUAGE_NAMES[lang]
    messages = [{"role": "system", "content": CHAT_PROMPT.format(situation=situation, language=language)}]
    for user_text, bot_text in FEW_SHOT:
        messages += [{"role": "user", "content": user_text}, {"role": "assistant", "content": bot_text}]
    messages.append({"role": "user", "content": state["text"]})
    write = get_stream_writer()                        # sends pieces to whoever is listening (the app)
    pieces = []
    try:
        for piece in chat_stream(runtime.context.llm_model, messages, max_tokens=80):
            pieces.append(piece)
            write({"token": piece})
        reply = "".join(pieces).strip()
        if not reply:
            raise ValueError("empty answer")
    except Exception:                                  # Ollama down / error / stuck 60 s -> never leave the user alone
        reply = FALLBACK[lang]
        write({"replace": reply})                      # tell the app to replace any half-written text
    return {"reply": reply, "history": [{"role": "bot", "text": reply}],
            "timings": {"chat_agent": time.perf_counter() - t}}
