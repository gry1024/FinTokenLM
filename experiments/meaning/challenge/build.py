"""Prepare two five-bit alternatives and their training counts. Existing caches only."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
import numpy as np
from meaning.build import BASE, year, panel, CACHE
from meaning.read import DATA, GROUPS, OFFSETS
from language.tape import elementary, labels

BASE_DIM = int(OFFSETS[3])


def encode(raw, ix, training=False):
    """A packet contains only current and preceding completed five-minute blocks."""
    b, _, u = raw
    v = b[:, 11] / u[0]
    n = b[:, 4] / u[2]
    r = b[:, 0] / u[0]
    peak = b[:, 12] / u[0]
    code = elementary(v[ix], r[ix], n[ix], peak[ix])
    # Use direct sums on the complete rolling window to avoid cancellation at
    # fixed cutoffs (e.g. exactly 1/2 of the training-period trade rate).
    if ix[0] < 11:
        raise ValueError("need twelve complete bars")
    windows = ix[:, None] + np.arange(-11, 1)
    activity = b[windows, 14].sum(1)
    moved = b[windows, 15].sum(1)
    prev = n[windows].mean(1)
    speed = (n[windows[:, -3:]].mean(1) + .2) / (prev + .2)
    change_bin = np.searchsorted([1, 4, 12, 30, 60, 120, 180], moved, side="right")
    accel_bin = np.searchsorted([.5, .9, 1.5], speed, side="right")
    change = 4 * change_bin + accel_bin
    rms = np.sqrt((v[windows] ** 2).mean(1))
    rb = np.searchsorted(2. ** np.array([-2, -1, -.5, 0, .5, 1, 2]), rms, side="right")
    nb = np.searchsorted([.5, 1., 2.], prev, side="right")
    history = 4 * rb + nb
    out = np.column_stack([change, history, activity]).astype("u1")
    if not training:
        return code, out
    # Rebuild only labels and elementary fields. The original training events
    # use the same single precision state. Future bars are used here alone.
    a = np.column_stack(
        [v, b[:, 3]/u[0], r, n, b[:, 6], peak, b[:, 5]/u[1]]
    ).astype("f")
    answer, names, _ = labels(a, ix)
    return code, out, answer.astype("u1"), names


def training(group, month):
    begin, end = panel.date(month, -2), panel.date(month, 0)
    cols, packets, answers = [], [], []
    for symbol in BASE:
        raw = year(group, month, symbol, True)
        t = raw[1]
        ix = np.flatnonzero((t >= begin) & (t + 3900 <= end))
        assert t[ix[0]] == begin and t[ix[-1] + 13] <= end
        code, out, y, names = encode(raw, ix, True)
        cols.append(code)
        packets.append(out[:, :2])
        answers.append(y)
    return summarize(cols, packets, answers, names, month)


def summarize(cols, packets, answers, names, month):
    ids = np.vstack(cols).astype("i4")
    extra = np.vstack(packets).astype("i4")
    z = np.vstack(answers)
    ids = np.column_stack([np.zeros(len(ids), "i4"), ids + OFFSETS[:3]])
    pairs = np.zeros((2, 32, BASE_DIM), "i4")
    targets = np.empty((2, 32, z.shape[1]), "i4")
    for j, field in enumerate(extra.T):
        for c in ids.T:
            table = np.bincount(field * BASE_DIM + c, minlength=32 * BASE_DIM)
            pairs[j] += table.reshape(32, BASE_DIM).astype("i4")
        for k, label in enumerate(z.T):
            targets[j, :, k] = np.bincount(field, label, minlength=32)
    with np.load(DATA / (month + ".npz")) as f:
        assert np.array_equal(f["labels"], names)
        assert np.all(pairs.sum(1) == f["gram"][0, :BASE_DIM])
        assert np.all(targets.sum(1) == f["cross"][0])
    return pairs, targets


def export():
    source = panel.home
    panel.home = lambda g: CACHE / "experiments/prior/run/field" if g == "prior" else source(g)
    books = {}
    for group in GROUPS:
        # Use only the already published timestamp and asset row order.
        with np.load(DATA / (group + ".npz")) as z:
            t, a, ids = z["t"], z["asset"], z["codes"][:, :3]
        from proof.read import load
        meta, _ = load(group)
        periods = t.astype("datetime64[s]").astype("datetime64[M]")
        out = np.empty((len(t), 3), "u1")
        for m in meta["months"]:
            if m not in books:
                books[m] = training(group, m)
            valid = np.flatnonzero(periods == np.datetime64(m))
            for j, symbol in enumerate(meta["assets"]):
                take = valid[a[valid] == j]
                if not len(take):
                    continue
                raw, ix, tt = panel.retrieve(group, symbol, m)
                assert np.array_equal(t[take], tt)
                codes, additions = encode(raw, ix)
                if not np.array_equal(codes, ids[take]):
                    raise ValueError(f"original IPD mismatch: {group} {m} {symbol}")
                out[take] = additions
            print(group, m, len(valid), flush=True)
        np.savez_compressed(HERE / f"{group}.npz", C=out[:, 0], H=out[:, 1], active=out[:, 2])
    months = sorted(books)
    np.savez_compressed(
        HERE / "readers.npz", months=months,
        pairs=np.stack([books[m][0] for m in months]),
        targets=np.stack([books[m][1] for m in months]),
    )


if __name__ == "__main__":
    export()
