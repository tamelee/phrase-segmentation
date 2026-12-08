"""Extract phrase boundaries ({ and }) from the raw kern tokens.

Output: one entry per *note* token (rests removed), in score order.
A '}' written on a rest (e.g. '4r}') means the phrase ended on the last
sounding note, so the mark is moved back to that note. A '{' on a rest is
moved forward to the next note.
"""
import re
from dataclasses import dataclass

STEPS = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
PITCH_RE = re.compile(r"([a-gA-G])\1*")


@dataclass
class NoteLabel:
    line_no: int
    token: str
    midi: int
    tie_continuation: bool   # token ends/continues a tie (']' or '_')
    phrase_start: int = 0
    phrase_end: int = 0


def kern_to_midi(token: str) -> int:
    letters = PITCH_RE.search(token).group(0)
    n = len(letters)
    octave = 3 + n if letters[0].islower() else 4 - n
    return 12 * (octave + 1) + STEPS[letters[0].lower()] + token.count("#") - token.count("-")


def is_rest(token: str) -> bool:
    return "r" in token


def extract_phrases(tokens):
    labels, pending_start = [], False
    for tok in tokens:
        t = tok.text
        if is_rest(t):
            if "}" in t:
                if not labels:
                    raise ValueError(f"line {tok.line_no}: phrase end before any note")
                labels[-1].phrase_end = 1
            if "{" in t:
                pending_start = True
            continue
        labels.append(NoteLabel(
            line_no=tok.line_no,
            token=t,
            midi=kern_to_midi(t),
            tie_continuation=("]" in t or "_" in t),
            phrase_start=int("{" in t or pending_start),
            phrase_end=int("}" in t),
        ))
        pending_start = False
    return labels


def check_balanced(labels):
    """Return a list of problems (empty if every '{' has a matching '}')."""
    problems, open_ = [], False
    for lab in labels:
        if lab.phrase_start:
            if open_:
                problems.append(f"line {lab.line_no}: '{{' before previous phrase closed")
            open_ = True
        if lab.phrase_end:
            if not open_:
                problems.append(f"line {lab.line_no}: '}}' without matching '{{'")
            open_ = False
    if open_:
        problems.append("last phrase never closed")
    return problems
