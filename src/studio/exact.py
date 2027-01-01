"""Overlay exact-price and integer count outcomes on the glossary, preserving earlier scores."""

from pathlib import Path
import sys, json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from engine.fields import series
from engine.market import utc, SOURCE
from language.lexicon import Lexicon
from language.tape import prepare
from studio.archive import emit
from meaning.ties.build import corpus
from meaning.ties.score import apply
import base64, gzip


def old_months():
    lex = Lexicon()
    periods = {"sep": (9, 10), "oct": (10, 11), "nov": (11, 12), "cal": (10, 12)}
    totals = {k: np.zeros((32, 3), "i8") for k in periods}
    for s in SOURCE:
        b, t, u = series(s)
        x, k, _, _ = prepare(b, t, u)
        w = lex.encode(x, k)[3]
        count = b[:, 4].astype("i8")
        for name, (l, r) in periods.items():
            start, stop = utc(f"2026-{l:02}-01"), utc(f"2026-{r:02}-01")
            j = np.flatnonzero((t >= start) & (t + 3900 <= stop))
            before = count[j[:, None] + np.arange(-11, 1)].sum(1)
            ix = j[:, None] + np.arange(2, 14)
            after = count[ix].sum(1)
            line = 6 * int(2 * u[2])
            up = b[ix, 0].sum(1) > 1e-8
            accel = 4 * (5 * after + line) > 7 * (5 * before + line)
            for h, arr in enumerate([np.ones(len(j)), up, accel]):
                totals[name][:, h] += np.bincount(w[j], arr, minlength=32).astype("i8")
    return totals


def build():
    old = json.loads((ROOT / "experiments/glossary/words.json").read_bytes())["words"]
    totals = old_months()
    names, t, a, y = corpus()
    fixed = apply("corpus", t, a, y)
    blob = json.loads((ROOT / "site/data/corpus.js").read_text().split("=", 1)[1].strip().rstrip(";"))
    raw = json.loads(gzip.decompress(base64.b64decode(blob)))
    c = raw["code"]
    past = np.frombuffer(base64.b64decode(c["bytes"]), dtype=c["dtype"]).reshape(c["shape"])
    wi = (t - raw["start"]) // 300
    codes = past[a, wi + raw["pre"]]
    totals["dec"] = np.column_stack(
        [
            np.bincount(codes, v, minlength=32).astype("i8")
            for v in (np.ones(len(t)), fixed[:, 2], fixed[:, 1])
        ]
    )
    patch = np.flatnonzero((y != fixed).any(1))
    replacements = [
        np.column_stack([wi[patch[a[patch] == j]], fixed[patch[a[patch] == j]] @ (1 << np.arange(6))])
        .ravel()
        .tolist()
        for j in range(len(names))
    ]
    for k, tab in totals.items():
        prev = [word["prob"][k] for word in old]
        assert np.array_equal(tab[:, 0], [r["n"] for r in prev])
        previous = np.array([np.rint([r["n"] * r[j] for j in ("up", "count")]) for r in prev]).sum(0)
        print(k, tab.sum(0), tab[:, 1:].sum(0) - previous)
    print("glossary overlay", emit("gloss-actual", dict(stats=totals, patch=replacements), False))


if __name__ == "__main__":
    build()
