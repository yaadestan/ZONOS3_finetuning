"""Persian text as this folder compares and cleans it."""

import re

SAME_LETTERS = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ـ": None, "\u200d": None, "\u200f": None, "\u200e": None})
HEARD_ALIKE = str.maketrans("يىكةأإآؤئۀ", "ییکهاااویه")
UNREADABLE = re.compile(r"[0-9۰-۹٠-٩A-Za-z@#%&*_=+<>{}\[\]\\/|~^$]")
SENTENCE_END = ".!?؟…"


def clean(text: str | None, *, whole: bool = False) -> str | None:
    """The transcript in one spelling, or None when it does not show how it was read (digits, Latin letters, signs).

    Only a ``whole`` sentence gets a missing full stop. Other text without one was cut inside a sentence, and is None.
    """
    text = re.sub(r'["«»]', "", (text or "").translate(SAME_LETTERS))
    text = re.sub(r"\s*\u200c[\s\u200c]*", lambda m: " " if re.search(r"\s", m[0]) else "\u200c", text)
    text = re.sub(r"\s+([.!?؟،؛:…])", r"\1", " ".join(text.split())).strip(" -")
    if not letters(text) or UNREADABLE.search(text):
        return None
    if text[-1] in SENTENCE_END:
        return text
    return text.rstrip("،؛: ") + "." if whole else None


def letters(text: str) -> str:
    return re.sub(r"[\W_]", "", text.lower().translate(HEARD_ALIKE))


def distance(a: str, b: str) -> int:
    """How many letters to add, drop or change to make one text the other."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        old, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            old, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, old + (x != y))
    return row[-1]


def wrong(wanted: str, heard: str) -> float:
    a, b = letters(wanted), letters(heard)
    return distance(a, b) / max(len(a), 1)
