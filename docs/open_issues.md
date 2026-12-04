# Open issues (to revisit at the end of the project)

## 1. The travel filter judges each message alone

**Problem.** The travel filter (Mistral, Module 2, prompt v3) sees only the current message. Short messages that
continue the conversation make no sense alone, so the filter may label them OTHER:

| Conversation | Message | Should be |
|---|---|---|
| after "flight tunis paris tomorrow" | "no, the day after tomorrow" (correction) | travel (change the date) |
| after "je cherche un billet pour paris" | "demain" (a date) | travel (date of the flight) |

**Temporary fix (in place now).** In the Supervisor, rules A (answer to our question) and B (follow-up/correction)
do not look at the filter: a topic in memory + a message bringing new values (place, date, amount...) = follow-up,
whatever the filter says.

**Weakness of the temporary fix (raised by the user).** A message can bring a value without being a follow-up,
e.g. "give me a recipe from sfax" after a weather question: it contains a place, so it would be treated
as a weather follow-up for Sfax.

**User's suggested solution.** Give the filter the context: append the previous messages (or the last
question/answer) to the current one, so the LLM judges "no, the day after tomorrow" knowing it follows a flight
search. Things to look at when we do it: how many previous messages to append, the extra time per call (longer
prompt), re-measuring on val (val messages have no context, so a small set of multi-turn conversations is also
needed), and whether the Supervisor's rule B can then rely on the filter again.

## 2. Travel filter: payment and food questions sometimes refused

Measured on val (run `2026-12-04_080846`, prompt v3): 15 of 387 travel questions refused (3.9%). Mostly payment
("Does Apple Pay work in Berlin?", "Acceptez-vous les paiements sans contact ?", "Il faut prendre du liquide pour
Mahdia"), food at a destination ("Où goûter la cuisine traditionnelle à Bizerte ?"), buying currency before a trip
("Should I buy Saudi riyals before going to Dubai?") and cost of living for a tourist. Only 1 non-travel message
let through. **Decision (user, 2026-12-04): keep v3 unchanged.** Adding examples chosen from val's mistakes would
make the val numbers optimistic; a currency rule would not help (the refused currency questions have no amount).
Possible later fix: a payment and a food example taken from train, judged on the test set at the end.

## 3. Speed

Measured end to end (warm): clarification ~2 s; short answers ~9–11 s; long lists 25–45 s (first words after
3.5–5.5 s, streamed). The brief's target is a full response in < 2 s: not reachable with Mistral 7B on a 4 GB GPU
(8.6 tokens/s). The user accepts long answers; streaming makes the wait visible.

## 4. NER: two places written side by side, and keyword-style typos

**Problem (found after retraining on en/fr, 2026-12-03).** The new NER model joins two lowercase places written
side by side into one entity: "flight tunis paris tomorrow" -> "tunis paris" (the previous model got it right).
Cause: most training examples of this pattern were in the third language removed from the project on 2026-12-03
(the previous train set had 26 such examples; 10 are left, 2 in English). Seen in val ("flight Nabeul Zarzis
today") and the challenge set ("flight jrba paris tmrw").

**Fix in place (user's choice A, a rule).** `split_two_places()` in `src/ner/rules.py`: a place span of 2+ words that
is not a known place as a whole is cut in two if both halves are known places (typos accepted). Val: places right in
325/325 messages (324 without the rule). Limit: only works for lexicon places (the only ones with travel data).
Not chosen (B): add keyword-style templates with two places (mainly English), re-split, retrain both models.

**Still wrong (model, not fixed):** "tmrw" labelled as a place; "djrba" in "vol djrba paris dmain" not found at all;
"tomorrow morning" / "demain matin" found as "tomorrow" / "demain" only (harmless: the rules drop the time of day).

## 5. The Responder can name the wrong weekday

Mistral 7B cannot work out weekdays: for "non, après-demain" (Friday 27 November) it wrote "samedi 27 novembre".
The numbers check cannot see it (27 is right). Writing the weekday next to the date in the prompt
("2026-11-27 (Friday)") did not help, so it was not kept. Possible fix: add the weekday to the date in the data
card / prompt in the user's language and tell Mistral to copy it, or forbid weekday names unless the user wrote one.
