# Essen Parser

This package builds a per-note dataset from the Essen Folksong Collection (`**kern`):
- **Features** come from **music21**.
- **Phrase boundaries** come from a raw-text kern parser that reads the `{` and `}` marks.
- **Alignment** is 1-to-1 per note and checked by MIDI pitch. If a file cannot be aligned exactly, it is skipped and listed in `errors.csv`, so no misaligned rows are written.

## Layout
```
project/
├── dataset/                 # clone of ccarh/essen-folksong-collection 
└── essen_parser/
    ├── parser.py            # read .krn (raw tokens + music21 Score)
    ├── phrase_extractor.py  # { and } -> per-note phrase_start / boundary
    ├── feature_extractor.py # bar, pitch, pos, dur, timeSignature (music21)
    ├── alignment.py         # align labels with music21 notes (pitch-verified)
    ├── dataset_builder.py   # walk every folder, write CSV + .gz
    └── verify.py            # independent check of the output against the raw files
```

## Run
```bash
pip install -r essen_parser/requirements.txt
python -m essen_parser.dataset_builder --dataset dataset --out output  
python essen_parser/verify.py                              
```

## Output columns (one row per note)
| column | meaning |
|---|---|
| song_id, collection, path, title | file id, sub-folder (e.g. `europa/deutschl/erk`) |
| note_idx | index of the note in the song |
| **bar** | measure number |
| **pitch** | MIDI pitch |
| **pos** | onset inside the bar, in quarter notes  |
| **dur** | duration in quarter notes |
| onset | absolute onset in quarter notes from the song start (used to find rests and IOIs) |
| **timeSignature** | e.g. `3/4`; `X` when there is no numeric meter (`*MX`, `*MZ`) |
| tie | 1 if the note continues a tie (`]` or `_`). Tied notes stay separate rows, as in the kern file and in music21 |
| phrase_start | 1 if the note opens a phrase |
| **boundary** | 1 if the note **ends** a phrase (the target label) |
| kern_line | line number in the .krn file, for tracing |

## Errors
- 15 files have unbalanced `{` `}` marks. They are kept and listed in `errors.csv`. Use `--strict` to drop them.
