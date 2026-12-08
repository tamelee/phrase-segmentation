"""Extract per-note features with music21.

bar(t)           measure number 
pitch(t)         MIDI pitch
pos(t)           onset position inside the bar, in quarter notes
dur(t)           duration in quarter notes
timeSignature(t) time signature, e.g. '3/4'; 'X' when the file has no
                 numeric meter (*MX irregular, *MZ, or no meter line)
onset            absolute onset in quarter notes from the start of the song
                 (not one of the 5 model features; needed to locate rests/IOIs)
"""
from dataclasses import dataclass

from music21 import meter, stream


@dataclass
class NoteFeatures:
    bar: int
    pitch: int
    pos: float
    dur: float
    timeSignature: str
    onset: float


def _round(x, nd=6):
    return round(float(x), nd)


def extract_features(score, default_ts: str = "X"):
    part = score.parts[0] if score.parts else score
    feats = []
    for n in part.recurse().notes:  # Notes only: rests are not rows
        if n.isChord:
            raise ValueError("chord found; Essen should be monophonic")
        measure = n.getContextByClass(stream.Measure)
        padding = measure.paddingLeft if measure is not None else 0.0
        offset_in_bar = n.getOffsetInHierarchy(measure) if measure is not None else n.offset
        ts = n.getContextByClass(meter.TimeSignature)
        feats.append(NoteFeatures(
            bar=measure.number if measure is not None else 0,
            pitch=n.pitch.midi,
            pos=_round(offset_in_bar + padding),
            dur=_round(n.duration.quarterLength),
            timeSignature=ts.ratioString if ts is not None else default_ts,
            onset=_round(n.getOffsetInHierarchy(part)),
        ))
    return feats
