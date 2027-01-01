"""Rebuild existing 2024–2026 July archive comparisons. No downloads, fitting or GPU."""
from pathlib import Path
import argparse
import os
import sys
import time
import resource

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
import numpy as np
from engine.market import BASE, CACHE, save
from engine.codec import assign
from cohort import panel
from meaning.revision import learn
from meaning.shelf.read import ARMS, GROUPS, LAGS, DATA, periods, archived


def encoders(g, m):
    assert m in periods(g)
    lex = panel.lexicon(learn.ORIGIN[g], m)
    with np.load(learn.PATH / m / "V.npz") as f:
        return lex, dict(f)


def encode(obs, pair):
    x, hand = obs
    lex, v = pair
    p = learn.old_prob(x, lex)[1]
    w = assign((p - lex.d["center"]) * lex.d["factor"], lex.d["book"])
    alt = assign(learn.new_prob(x, v) * learn.FACTOR, v["book"])
    return np.column_stack([w, alt, hand[:, 0]]).astype("u1")


def matrix(b, t, j, start, now, first, current):
    # Three independent pairs of input scale and word dictionary. C only uses scale.
    a = learn.design(b, t, start, j)
    h = learn.design(b, t, now, j)
    return np.stack([encode(a, first), encode(h, first), encode(h, current)])


def train_counts(g, m, first, current, units):
    """Tabulate cells for both alternative definitions of the SAME target label."""
    counts = np.zeros((3, len(ARMS), 32, 45), "i4")
    begin, stop = panel.date(m, -2), panel.date(m)
    for name in BASE:
        b, t, u = learn.source(g, m, name)
        if name not in units:
            assert m == periods(g)[0]
            units[name] = u
        fixed = units[name]
        j = np.flatnonzero((t >= begin) & (t + 3900 <= stop))
        assert t[j[0]] == begin and t[j[-1]+13] == stop
        ids = matrix(b, t, j, fixed, u, first, current)
        answer = np.column_stack([np.ones(len(j)), learn.targets(b, fixed, j)[:, 44:],
                                  learn.targets(b, u, j)[:, 44:]])
        eye = np.eye(32)
        for setup, words in enumerate(ids):
            for a, code in enumerate(words.T):
                counts[setup, a] += (eye[code].T @ answer).astype("i4")
    with np.load(DATA / "fit" / (m + ".npz")) as f:
        indices = [list(f["fields"]).index(a) for a in ARMS]
        np.testing.assert_array_equal(counts[2, :, :, 0], f["n"][indices])
        np.testing.assert_array_equal(counts[2, :, :, 23:], f["cross"][indices, :, 44:])
    return counts


def snapshots(g, months, books):
    """Only already scored market-hours count. Reuse the original panel row order."""
    z, codes, answer = archived(g)
    times = z["t"].astype("datetime64[s]").astype("datetime64[M]")
    frozen = np.zeros((len(times), 22), "u1")
    alternatives = np.empty((len(times), 2, len(ARMS)), "u1")
    units = np.zeros((len(months), len(z["assets"]), 3))
    aged = []
    source = "revision-" + g
    for mi, m in enumerate(months):
        take = times == np.datetime64(m)
        if mi >= max(LAGS):
            old = np.empty((take.sum(), len(LAGS), len(ARMS)), "u1")
        for asset, name in enumerate(z["assets"]):
            rows = np.flatnonzero(take & (z["asset"] == asset))
            if not len(rows):
                continue
            raw, j, t = panel.retrieve(source, name, m)
            b, tt, u = raw
            np.testing.assert_array_equal(t, z["t"][rows])
            units[mi, asset] = u
            initial = units[0, asset]
            assert np.all(initial > 0)
            ids = matrix(b, tt, j, initial, u, books[0], books[mi])
            np.testing.assert_array_equal(ids[2], codes[rows])
            alternatives[rows] = ids[:2].transpose(1, 0, 2)
            # Long-window displacement starts at t+5, so both exact closes
            # are in the current month. Do not reuse a rounded net return.
            with np.load(CACHE / source / "cells" / f"{name}-{m}.npz") as f:
                cells = f["g"][19::20]
            np.testing.assert_array_equal(cells[:, 0] * 15 + 15, tt[372:])
            close = np.r_[np.full(372, np.nan), cells[:, 4]]
            assert j.min() + 1 >= 372
            frozen[rows] = learn.targets(b, initial, j, close)[:, 44:]
            np.testing.assert_array_equal(learn.targets(b, u, j, close)[:, 44:], answer[rows])
            if mi >= max(LAGS):
                offset = rows - np.flatnonzero(take)[0]
                for k, lag in enumerate(LAGS):
                    old_u = units[mi-lag, asset]
                    assert np.all(old_u > 0)
                    old[offset, k] = encode(learn.design(b, tt, old_u, j), books[mi-lag])
        if mi >= max(LAGS):
            aged.append(old)
        print("received", g, m, int(take.sum()), flush=True)
    return dict(codes=alternatives, frozen=np.packbits(frozen, axis=1),
                t=z["t"].astype("<u4"), asset=z["asset"], assets=z["assets"],
                units=units, ages=np.concatenate(aged))


def build(group):
    start = time.monotonic()
    months = periods(group)
    books = [encoders(group, m) for m in months]
    source_units = {}
    all_counts = []
    for m, model in zip(months, books):
        c = train_counts(group, m, books[0], model, source_units)
        all_counts.append(c)
        print("source", m, c[0, 0, :, 0].sum(), round(time.monotonic()-start, 1), "s",
              resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, "MiB", flush=True)
    data = snapshots(group, months, books)
    save(HERE / (group + ".npz"), periods=months, arms=ARMS, lags=LAGS,
         source=BASE, source_units=np.stack([source_units[s] for s in BASE]),
         counts=np.stack(all_counts), **data)
    print("done", group, round(time.monotonic()-start, 1), "s",
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, "MiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", nargs="?", choices=GROUPS)
    args = parser.parse_args()
    for g in [args.group] if args.group else GROUPS:
        build(g)
