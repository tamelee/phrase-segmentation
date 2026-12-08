"""Read .krn files: raw text for the boundary pipeline, music21 Score for features."""
import re
from dataclasses import dataclass, field
from pathlib import Path

import logging

from music21 import converter, environment

# music21 warns on every "*MX" (irregular meter); handled downstream as timeSignature="X"
logging.getLogger("music21").setLevel(logging.ERROR)
environment.UserSettings  # noqa: ensure environment is loaded

ENCODING = "latin-1"  # Essen files contain latin-1 characters in comments


@dataclass
class KernToken:
    """One data token of the **kern spine (a note or a rest)."""
    line_no: int
    text: str


@dataclass
class KernFile:
    path: Path
    text: str
    metadata: dict = field(default_factory=dict)
    tokens: list = field(default_factory=list)


def read_raw(path) -> KernFile:
    """Read a .krn file and return its reference records and note/rest tokens in order."""
    path = Path(path)
    text = path.read_text(encoding=ENCODING)
    kf = KernFile(path=path, text=text)
    # split on '\n' only: str.splitlines() also breaks on latin-1 bytes such as
    # '\x85', which appear in some Essen comments and would shift line numbers
    for i, line in enumerate(text.split("\n"), start=1):
        line = line.split("\t")[0].strip()  # Essen is monophonic: first spine only
        if not line:
            continue
        if line.startswith("!!!"):
            key, _, value = line[3:].partition(":")
            kf.metadata[key.strip()] = value.strip()
            continue
        # comments, interpretations, barlines, null tokens
        if line.startswith(("!", "*", "=")) or line == ".":
            continue
        kf.tokens.append(KernToken(line_no=i, text=line))
    return kf


# Meter lines music21 cannot read: '*M5/1%%%2+3%' (grouping suffix) and
# '*MFREI4/4' (free 4/4). Normalise them to '*M5/1' / '*M4/4'. Line count is
# unchanged, so token order and line numbers stay identical.
_METER_FIX = re.compile(r"^\*M(?:FREI)?(\d+/\d+)\S*", re.MULTILINE)


def read_music21(kf: KernFile):
    """Parse the same file with music21 (from text, avoiding encoding problems)."""
    return converter.parse(_METER_FIX.sub(r"*M\1", kf.text), format="humdrum")
