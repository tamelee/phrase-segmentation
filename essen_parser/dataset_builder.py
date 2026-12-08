"""Build the per-note dataset from every .krn file under dataset/.

Usage:
    python -m essen_parser.dataset_builder --dataset dataset --out output
Produces:
    output/essen_dataset.csv
    output/essen_dataset.gz
    output/errors.csv         (files skipped, with the reason)
"""
import argparse
import csv
import gzip
import shutil
import sys
from pathlib import Path

from .alignment import align
from .feature_extractor import extract_features
from .parser import read_music21, read_raw
from .phrase_extractor import check_balanced, extract_phrases

COLUMNS = ["song_id", "collection", "path", "title", "note_idx",
           "bar", "pitch", "pos", "dur", "timeSignature", "onset",
           "tie", "phrase_start", "boundary", "kern_line"]


def process_file(path: str, root: str, strict: bool):
    p, root = Path(path), Path(root)
    rel = p.relative_to(root)
    try:
        kf = read_raw(p)
        labels = extract_phrases(kf.tokens)
        if not labels:
            return [], "no notes in file"
        problems = check_balanced(labels)
        if problems and strict:
            return [], f"unbalanced phrases: {'; '.join(problems)}"
        feats = extract_features(read_music21(kf), default_ts="X")
        rows = align(feats, labels)
    except Exception as e:
        return [], f"{type(e).__name__}: {e}"

    meta = dict(
        song_id=p.stem,
        collection=str(rel.parent),
        path=str(rel),
        title=kf.metadata.get("OTL", "")
    )
    warning = f"WARNING unbalanced phrases: {'; '.join(problems)}" if problems else None
    return [{**meta, **r} for r in rows], warning


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", default="./data/dataset",
                    help="root folder with the Essen .krn files")
    ap.add_argument("--out", default="./data/output")
    ap.add_argument("--strict", action="store_true",
                    help="skip files with unbalanced { }")
    args = ap.parse_args(argv)

    root = Path(args.dataset)
    files = sorted(str(p) for p in root.rglob("*.krn"))

    if not files:
        sys.exit(f"No .krn files found under {root.resolve()}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    csv_path = out / "essen_dataset.csv"
    gzip_path = out / "essen_dataset.gz"
    err_path = out / "errors.csv"

    n_ok = n_rows = 0
    issues = []

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()

        for i, path in enumerate(files, 1):
            rows, msg = process_file(path, str(root), args.strict)

            if rows:
                writer.writerows(rows)
                n_ok += 1
                n_rows += len(rows)

            if msg:
                issues.append((
                    str(Path(path).relative_to(root)),
                    "skipped" if not rows else "kept",
                    msg
                ))

            if i % 500 == 0 or i == len(files):
                print(
                    f"[{i}/{len(files)}] songs ok={n_ok} notes={n_rows}",
                    flush=True
                )

    with open(csv_path, "rb") as src, gzip.open(gzip_path, "wb") as dst:
        shutil.copyfileobj(src, dst)

    with open(err_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "status", "message"])
        w.writerows(issues)

    skipped = sum(1 for _, s, _ in issues if s == "skipped")

    print(
        f"\nDone: {n_ok}/{len(files)} songs, {n_rows} notes, "
        f"{skipped} skipped -> {csv_path}, {gzip_path} "
        f"(issues: {err_path})"
    )


if __name__ == "__main__":
    main()
