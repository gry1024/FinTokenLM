"""Matched meaning of W for strictly held-out assets.
The frozen September lexicon and its 32 descriptors are shared by all months.
"""

from pathlib import Path
import sys, json, csv, gzip

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from language.dataset import create, one
from language.tape import labels
from language.lexicon import Lexicon
from engine.market import GATE, NEW, utc, iso
from semantics import score
from study.stats import write

HERE = Path(__file__).resolve().parent


def detail(d, j, lex):
    sl = slice(j - 11, j + 14)
    _, _, _, w, _ = lex.encode(d["x"][sl], d["k"][sl])
    t = d["t"][sl]
    return dict(unit=d["u"], rows=np.column_stack([t, d["c"][sl], w, d["a"][sl]]))


def run():
    create("blind")
    lex = Lexicon()
    source = lambda: ((s, one("blind", s)) for s in NEW)
    start = utc("2026-12-02T01:00")
    last = utc("2026-12-30T22:00")
    frozen = json.loads((HERE / "data/results/frozen.json").read_text())
    names, t, r = score.collect(source(), lex, labels, start - 21600, last + 3900, GATE)
    book = score.dictionary(lex)
    pairs = score.match(t, r)
    panel = score.evaluate(names, t, r, book, frozen, pairs)
    tests = list(panel["endpoints"].values())
    for test, adj in zip(tests, score.holm([a.get("p", 1.0) for a in tests])):
        test["holm"] = adj
    for test, adj in zip(panel["words"], score.holm([a.get("p", 1.0) for a in panel["words"]])):
        test["holm"] = adj
    write(HERE / "data/results/holdout.json", panel)
    a, b = score.selected(pairs, r, book).T
    n = len(t)
    cols = [
        "utc",
        "origin",
        "a",
        "b",
        "i",
        "p",
        "d",
        "w_high",
        "w_low",
        "past1_high",
        "past1_low",
        "past6_high",
        "past6_low",
        "p_high",
        "p_low",
        "ratio_high",
        "ratio_low",
        "event_high",
        "event_low",
    ]
    seen = set()
    display = []
    with gzip.open(HERE / "data/results/holdout.csv.gz", "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        for j in np.lexsort((b // n, a // n, t[a % n])):
            hi, lo = a[j], b[j]
            pos = hi % n
            at = int(t[pos])
            wh, wl = int(r[hi, score.W]), int(r[lo, score.W])
            row = [
                iso(at),
                at,
                names[hi // n],
                names[lo // n],
                *r[hi, :3].astype(int).tolist(),
                wh,
                wl,
                *[float(r[k, w]) for w in (score.V1, score.V6) for k in (hi, lo)],
                book[wh, 0],
                book[wl, 0],
                float(r[hi, score.AMP]),
                float(r[lo, score.AMP]),
                int(r[hi, score.Y.start]),
                int(r[lo, score.Y.start]),
            ]
            writer.writerow(row)
            week = min(3, (at - utc("2026-12-01")) // 604800)
            valid = row[4] > 0 and row[5] > 0
            if week in seen or not valid:
                continue
            seen.add(week)
            record = dict(zip(cols, row))
            for sym, key in [(row[2], "high"), (row[3], "low")]:
                d = one("blind", sym)
                record[key] = detail(d, np.searchsorted(d["t"], at), lex)
            display.append(record)
    write(HERE / "data/results/examples.json", display)
    print("matched", len(pairs), "selected", len(a))
    for k, x in panel["endpoints"].items():
        print(k, {key: x[key] for key in ("n", "delta", "p", "holm", "ci", "pred_gap") if key in x})
    print(
        "tight",
        panel["tight"].get("n"),
        panel["tight"].get("delta"),
        "within",
        panel["within"].get("delta"),
    )


if __name__ == "__main__":
    run()
