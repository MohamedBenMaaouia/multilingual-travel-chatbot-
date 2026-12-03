"""Module 4 - the NER's word-level plumbing, shared by TRAINING (src/ner/train.py) and the BOT (src/ner/extract.py).

One copy on purpose: if training and the bot cut a message into words differently, the model would see at run time
something other than what it learned from, and nothing would crash - the answers would just silently get worse.

    split_words("Vol Tunis-Djerba demain ?")
    -> [("Vol", 0, 3), ("Tunis", 4, 9), ("-", 9, 10), ("Djerba", 10, 16), ("demain", 17, 23), ("?", 24, 25)]

    bio_labels(text, entities)  character spans -> one BIO label per word      (training)
    tags_to_spans(words, tags)  one BIO tag per word -> entities with offsets   (prediction)

BIO = B-LOC first word of a place, I-LOC following words of the same place, same for DATE, O = not an entity.
"""
import re

LABELS = ["O", "B-LOC", "I-LOC", "B-DATE", "I-DATE"]
WORD_RE = re.compile(r"\w+|[^\w\s]")      # words, and every punctuation mark on its own (incl. ' and -)


def split_words(text):
    """[(word, start, end)] with character offsets into text (end exclusive)."""
    return [(m.group(), m.start(), m.end()) for m in WORD_RE.finditer(text)]


def bio_labels(text, entities):
    """-> (words, labels, misaligned). A word gets an entity's label if it lies inside the entity's span.
    misaligned = entities whose span does not start and end on word boundaries (should be 0: checked by the tests)."""
    words = split_words(text)
    labels = ["O"] * len(words)
    misaligned = 0
    for e in entities:
        inside = [i for i, (_, s, t) in enumerate(words) if s >= e["start"] and t <= e["end"]]
        covered = "".join(text[words[i][1]:words[i][2]] for i in inside)
        if not inside or covered != re.sub(r"\s+", "", text[e["start"]:e["end"]]):
            misaligned += 1
            continue
        for k, i in enumerate(inside):
            labels[i] = ("B-" if k == 0 else "I-") + e["label"]
    return [w for w, _, _ in words], labels, misaligned


def tags_to_spans(text, words, tags):
    """One tag per word -> [{text, label, start, end}]. An I- tag that does not continue the previous entity
    (different label, or a gap) starts a new entity instead of being dropped."""
    spans = []
    for i, tag in enumerate(tags):
        if tag == "O":
            continue
        label = tag[2:]
        continues = tag.startswith("I-") and spans and spans[-1]["label"] == label and spans[-1]["last"] == i - 1
        if continues:
            spans[-1]["end"], spans[-1]["last"] = words[i][2], i
        else:
            spans.append({"label": label, "start": words[i][1], "end": words[i][2], "last": i})
    return [{"text": text[s["start"]:s["end"]], "label": s["label"], "start": s["start"], "end": s["end"]}
            for s in spans]
