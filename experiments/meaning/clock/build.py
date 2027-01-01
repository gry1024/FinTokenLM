"""Build calibration counts, and supplement only missing readings on the reserve panels."""
from pathlib import Path
import os
import sys
import argparse

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
import numpy as np
from cohort import panel
from engine.market import BASE, CACHE, save
from engine.codec import assign
from language.lexicon import Lexicon
from meaning.revision import learn
from proof.read import load

ARMS = ("W", "C", "S", "H", "V", "D")
PRIOR = CACHE / "experiments/prior/run/field"


def prior_source(m, name):
    rows = []
    for k in (-4, -3, -2, -1):
        file = PRIOR / "year" / f"{name}-{np.datetime64(m, 'M') + k}.npz"
        with np.load(file) as f:
            rows.append((f["b"], f["t"]))
    return (*[np.concatenate(x) for x in zip(*rows)], panel.scale(rows[0][0]))


def encoders(m):
    if m < "2024-08":
        return Lexicon(PRIOR / "walk" / m / "sequence" / "lexicon.npz"), None
    return panel.lexicon("early" if m < "2025-08" else "cohort", m), learn.load_fit(m)


def encode(raw, j, lex, models):
    x, hand = learn.design(*raw, j)
    if models is not None:
        ids = learn.encode(x, hand, lex, models)[0]
        return ids[:, [learn.ARMS.index(a) for a in ARMS]]
    hist, p = learn.old_prob(x, lex)
    w = assign((p - lex.d["center"]) * lex.d["factor"], lex.d["book"])
    s = assign(hist, lex.d["shape"])
    return np.column_stack([w, hand[:, 0], s, hand[:, 1]]).astype("u1")


def train(group, m):
    lex, models = encoders(m)
    names = ARMS[:4] if models is None else ARMS
    # Row 0 is all phases. Rows 1 and 2 keep identical equations for :00 and :30.
    counts = np.zeros((3, len(names), 32, 67), "i4")
    base = np.zeros((12, 67), "i4")
    start, stop = panel.date(m, -2), panel.date(m)
    for symbol in BASE:
        raw = prior_source(m, symbol) if models is None else learn.source(group, m, symbol)
        b, t, u = raw
        j = np.flatnonzero((t >= start) & (t + 3900 <= stop))
        ids = encode(raw, j, lex, models)
        y = np.column_stack([np.ones(len(j)), learn.targets(b, u, j)])
        phase = (t[j] % 3600) // 300
        base += (np.eye(12)[phase].T @ y).astype("i4")
        for col, code in enumerate(ids.T):
            one = np.eye(32)[code]
            counts[0, col] += (one.T @ y).astype("i4")
            for slot, use in ((1, phase == 0), (2, phase == 6)):
                counts[slot, col] += (one[use].T @ y[use]).astype("i4")
    if models is not None:
        with np.load(learn.OUTPUT / "fit" / (m + ".npz")) as f:
            ix = [list(f["fields"]).index(a) for a in names]
            np.testing.assert_array_equal(counts[0, :, :, 0], f["n"][ix])
            np.testing.assert_array_equal(counts[0, :, :, 1:], f["cross"][ix])
    result = {"arms": np.asarray(names), "phase": counts[1:].astype("<u2"), "base": base}
    assert counts[1:].max() < 65536
    if models is None:
        result["all"] = counts[0]
    save(HERE / "fit" / (m + ".npz"), **result)
    print(m, "training rows", *counts[:, 0, :, 0].sum(1), flush=True)


def reserve(group):
    """Test label arithmetic matches revision, using the true boundary closes."""
    meta, _ = load(group)
    with np.load(HERE.parent / "data" / (group + ".npz")) as f:
        t, asset, ws = f["t"], f["asset"], f["codes"][:, 3:5]
        old = np.unpackbits(f["labels"], count=66, axis=1)
    with np.load(HERE.parent / "challenge" / (group + ".npz")) as f:
        original = np.column_stack([ws[:, 0], f["C"], ws[:, 1], f["H"]])
    extra = np.zeros((len(t), 0 if group == "prior" else 2), "u1")
    month = t.astype("datetime64[s]").astype("datetime64[M]")
    rebuilt = np.empty_like(old)
    for m in meta["months"]:
        lex, models = encoders(m)
        prev = str(np.datetime64(m, "M") - 1)
        for i, name in enumerate(meta["assets"]):
            rows = np.flatnonzero((month == np.datetime64(m)) & (asset == i))
            if not len(rows):
                continue
            raw, j, stamp = panel.retrieve(group, name, m)
            b, ends, u = raw
            np.testing.assert_array_equal(t[rows], stamp)
            ids = encode(raw, j, lex, models)
            np.testing.assert_array_equal(ids[:, :4], original[rows])
            extra[rows] = ids[:, 4:]
            # At midnight the origin close belongs to the immediately previous month.
            with np.load(panel.loc(group, name, prev)) as z:
                prev_close = z["end"].item()
            with np.load(CACHE / group / "cells" / f"{name}-{m}.npz") as z:
                cells = z["g"][19::20]
            np.testing.assert_array_equal(cells[:, 0] * 15 + 15, ends[372:])
            close = np.r_[np.full(371, np.nan), prev_close, cells[:, 4]]
            rebuilt[rows] = learn.targets(b, u, j, close)
        print(group, m, flush=True)
    diff = np.flatnonzero((old != rebuilt).ravel())
    save(HERE / (group + ".npz"), extra=extra, flip=diff.astype("<u4"),
         assets=np.asarray(meta["assets"]), n=len(t))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=("fit", "reserve", "all"))
    args = cli.parse_args()
    if args.part != "reserve":
        for k in range(34):
            m = str(np.datetime64("2023-10", "M") + k)
            train("first" if m < "2025-08" else "late", m)
    if args.part != "fit":
        for name in ("transfer", "early", "prior"):
            reserve(name)
