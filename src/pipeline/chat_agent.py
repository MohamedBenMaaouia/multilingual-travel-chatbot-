"""Stage 3 - the Chat agent: everything that is not a travel request.

Greetings, thanks, off-topic questions, and messages the Supervisor found unclear. Mistral writes a short reply
in the conversation's language; the reply is STREAMED (sent piece by piece to the app while Mistral writes),
so the first words appear after ~1 s even though the whole reply takes ~5-10 s on our GPU.

The fallback is for FAILURES only (Ollama down, an error, or a call stuck for 60 s), never for slowness.
"""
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
    "other": "it is a greeting, thanks, small talk or an off-topic question.",
}

FALLBACK = {
    "en": "I'm your travel assistant. How can I help with your trip?",
    "fr": "Je suis votre assistant de voyage. Comment puis-je vous aider pour votre voyage ?",
}


def chat_agent_node(state: ChatState, runtime: Runtime[Context]):
    t = time.perf_counter()
    lang = state.get("conv_lang") or "en"
    situation = SITUATIONS["unclear" if "unclear" in state.get("route_reason", "") else "other"]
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
