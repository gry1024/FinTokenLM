"""A concordance of the December tape. Store per-block observations once.

Retrieval is exploratory. The observed outcomes are never used to choose
phrase boundaries, fit a model or supply features to the worker.
"""

from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import ROOT, CACHE, GATE, NEW, utc
from engine.fields import series
from language.tape import prepare, labels
from language.lexicon import Lexicon
from context import levels
from studio.archive import emit, typed


def build():
    names = NEW
    lex = Lexicon()
    start = utc("2026-12-02T01:00")
    end = utc("2026-12-30T22:00")
    origin = utc("2026-12-01T00:05")
    T = np.arange(start, end + 1, 300)
    ib = np.arange((start - origin) // 300, (end - origin) // 300 + 1)
    with np.load(ROOT / "src/context" / "weights" / "past.npz") as f:
        past = dict(f)
    archive = {
        k: [] for k in ("code", "level", "active", "jump", "R", "labels", "rv", "ret", "count", "flow")
    }
    units = []
    picked = {}
    bitnames = ["amplitude12>1.3", "count12>1.75", "body12>0", "flow12>0.3", "jump12>0.5"]
    for s in names:
        b, t, u = series(s, "blind")
        if not np.array_equal(t[ib], T):
            raise ValueError("incorrect origin times")
        units.append(u)
        x, k, a, c = prepare(b, t, u)
        w = lex.encode(x, k)[3]
        archive["code"].append(w.astype("u1"))
        archive["R"].append(levels.infer(past, x)[0].astype("u1"))
        y, labels_, _ = labels(a, ib)
        rv = np.linalg.norm(b[ib[:, None] + np.arange(2, 14), 11], axis=1)
        event = np.column_stack([y[:, labels_.index(n)] for n in bitnames] + [rv > u[0] * GATE])
        archive["level"].append((rv / (u[0] * GATE)).astype("<f4"))
        archive["labels"].append((event @ (1 << np.arange(6))).astype("u1"))
        archive["active"].append(b[:, 14].astype("u1"))
        archive["jump"].append(b[:, 12].astype("<f4"))
        archive["rv"].append(b[:, 11].astype("<f4"))
        archive["ret"].append(b[:, 0].astype("<f4"))
        archive["flow"].append(np.rint(10000 * b[:, 6]).astype("<i2"))
        archive["count"].append(b[:, 4].astype("<i4"))
    coded = np.asarray(archive["code"])[:, ib]
    events = np.asarray(archive["labels"])
    byword = json.loads((ROOT / "experiments/glossary/words.json").read_text())["words"]
    for j in range(32):
        mask = coded == j
        q = byword[j]["prob"]["dec"]
        if int(mask.sum()) != q["n"]:
            raise ValueError("frequency mismatch for " + str(j))
        for i, label in enumerate(("amp", "count", "up", "buy", "jump", "risk")):
            if abs(((events[mask] >> i) & 1).mean() - q[label]) > 0.000001:
                raise ValueError((j, label))
    pairs = json.loads((ROOT / "experiments/glossary/evidence.json").read_text())["examples"]
    for pair in pairs.values():
        for key in ("a", "b"):
            sample = pair[key]
            symbol = sample["asset"]
            if symbol in picked:
                continue
            t = sample["t"]
            g = []
            for f in sorted((CACHE / "market").glob(symbol + "-2026-12-??-cells.npz")):
                with np.load(f) as z:
                    raw = z["g"]
                select = (raw[:, 0] * 15 >= t - 3600) & (raw[:, 0] * 15 < t)
                if select.any():
                    g.extend(raw[select, 5].astype(int).tolist())
            if len(g) != 240:
                raise ValueError("missing 15s history for " + symbol)
            picked[symbol] = g
    print(
        len(NEW),
        len(T),
        emit(
            "corpus",
            dict(
                assets=names,
                origin=origin,
                units=units,
                start=start,
                end=end,
                pre=int(ib[0]),
                n=len(T),
                trace=picked,
                **{k: typed(np.stack(v)) for k, v in archive.items()},
            ),
        ),
    )


if __name__ == "__main__":
    build()
