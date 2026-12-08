"""Align music21 notes with kern boundary labels.

Alignment is 1-to-1 by index and is verified by MIDI pitch,
so a file is rejected rather than labelled wrongly.
"""


class AlignmentError(Exception):
    pass


def align(features, labels):
    if len(features) != len(labels):
        raise AlignmentError(f"note count differs: music21={len(features)} kern={len(labels)}")
    rows = []
    for i, (f, lab) in enumerate(zip(features, labels)):
        if f.pitch != lab.midi:
            raise AlignmentError(
                f"pitch mismatch at note {i} (kern line {lab.line_no}, token '{lab.token}'): "
                f"music21={f.pitch} kern={lab.midi}")
        rows.append(dict(
            note_idx=i,
            bar=f.bar,
            pitch=f.pitch,
            pos=f.pos,
            dur=f.dur,
            timeSignature=f.timeSignature,
            onset=f.onset,
            tie=int(lab.tie_continuation),
            phrase_start=lab.phrase_start,
            boundary=lab.phrase_end,      # 1 = this note ends a phrase
            kern_line=lab.line_no,
        ))
    return rows
