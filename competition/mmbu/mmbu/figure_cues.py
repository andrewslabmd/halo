"""Preserve references to markings already printed in source figures."""

import re

PALETTE = (
    "red",
    "green",
    "blue",
    "cyan",
    "magenta",
    "yellow",
    "pink",
    "orange",
    "purple",
    "black",
    "white",
    "gray",
    "grey",
    "violet",
    "brown",
    "turquoise",
    "lime",
    "gold",
    "teal",
)
COLOUR = re.compile(r"\b(" + "|".join(PALETTE) + r")\b", re.I)


def figure_text(question):
    text = question["question"]
    for i, (index, capital) in enumerate(question.get("figure_cues", [])):
        word = PALETTE[index]
        text = text.replace(f"{{cue{i}}}", word.capitalize() if capital else word)
    return text


def store_figure_cues(question):
    cues = []

    def token(match):
        word = match[0]
        cues.append((PALETTE.index(word.lower()), word[0].isupper()))
        return f"{{cue{len(cues) - 1}}}"

    text = COLOUR.sub(token, question["question"])
    if cues:
        question.update(question=text, figure_cues=cues)


MARKED = {
    "outline": (
        "Compare the shape and position of the indicated region with its surroundings. ",
        " Give the specific name or finding.",
    ),
    "box": (
        "Inspect the contents of the box and their appearance relative to the surrounding field. ",
        " Give the specific label.",
    ),
}


def drawing_identity(question):
    """Seed the mark with the source wording so a longer prompt keeps the same pixels."""
    kind = question.get("type")
    if kind in MARKED:
        prefix, suffix = MARKED[kind]
        text = question.get("question", "")
        if text.startswith(prefix) and text.endswith(suffix):
            return {**question, "question": text[len(prefix) : -len(suffix)]}
    return question
