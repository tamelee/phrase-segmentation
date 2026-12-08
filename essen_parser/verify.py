import csv, re, sys
from fractions import Fraction
from pathlib import Path
from collections import defaultdict
sys.path.insert(0, ".")  # run from the folder that contains essen_parser/ and dataset/
from essen_parser.parser import read_raw

def dur(tok):
    m = re.search(r"(\d+)(\.*)", tok); n = int(m.group(1))
    d = Fraction(8) if n == 0 else Fraction(4, n)
    return d * (2 - Fraction(1, 2 ** len(m.group(2))))

rows = defaultdict(list)
for r in csv.DictReader(open("output/essen_dataset.csv")): rows[r["path"]].append(r)
files = sorted(str(p.relative_to("dataset")) for p in Path("dataset").rglob("*.krn"))
print("missing:", [f for f in files if f not in rows])
bad = defaultdict(int); examples = {}
for f, rs in rows.items():
    lines = Path("dataset", f).read_text(encoding="latin-1").split("\n")
    # independent: walk raw lines, track bar number, onset since barline, meter
    bar, pos, ts, seen_bar, exp = 0, Fraction(0), "X", 0, []
    t_abs = Fraction(0)
    pickup = []
    for i, ln in enumerate(lines, 1):
        t = ln.split("\t")[0].strip()
        if re.match(r"\*M(?:FREI)?\d+/\d+", t): ts = re.match(r"\*M(?:FREI)?(\d+/\d+)", t).group(1)
        elif t.startswith("*M"): ts = "X"
        elif t.startswith("="):
            m = re.match(r"=(\d+)", t)
            if m: bar = int(m.group(1))
            if seen_bar < 2 and (pickup or seen_bar == 1):   # first measure with notes
                seen_bar = 2
                if ts != "X" and pickup:
                    num, den = map(int, ts.split("/")); full = Fraction(4*num, den)
                    if pos < full:
                        for e in pickup: e["pos"] += full - pos
            elif seen_bar == 0:
                seen_bar = 1
            pos = Fraction(0)
        elif t and not t.startswith(("!", "*")) and t != ".":
            d = dur(t)
            if "r" not in t:
                e = dict(line=i, bar=bar, pos=pos, dur=d, ts=ts, onset=t_abs); exp.append(e)
                if seen_bar < 2: pickup.append(e)
            pos += d
            t_abs += d
    if len(exp) != len(rs): bad["count"] += 1; examples.setdefault("count", f); continue
    for e, r in zip(exp, rs):
        for k, ek in [("bar","bar"),("pos","pos"),("dur","dur"),("timeSignature","ts"),("onset","onset"),("kern_line","line")]:
            a = r[k]; b = e[ek]
            ok = abs(float(a) - float(b)) < 1e-4 if k in ("pos","dur","onset") else str(a) == str(b)
            if not ok:
                bad[k] += 1; examples.setdefault(k, (f, r["kern_line"], a, str(b)))
print("rows:", sum(map(len, rows.values())), "mismatches:", dict(bad)); print(examples)
