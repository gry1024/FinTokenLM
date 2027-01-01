"""Regenerate additional codes and calibration counts, without downloading data.
Run once with the adjacent July weights, raw local cache, NumPy and sklearn.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[4]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from meaning.attention.summer.setting import (
    TRANSFER,
    M,
    MONTHS,
    HERE,
    CODES,
    OLD,
    FIELDS,
    GATES,
    N,
    archive,
)
from meaning.attention.decision import fit as prior
from meaning.attention.mix_fit import product
from meaning.revision import learn
from meaning.transfer import freeze
from engine.market import BASE
from cohort import panel
import numpy as np
from threadpoolctl import threadpool_limits


def build_ids(data, ix, books, cuts, trees):
    x, hand = prior.xdata(data, ix)
    original, _ = freeze.encode(x[:, :71], hand, *books)
    ids = [original[:, freeze.ALL.index(a)] for a in OLD]
    _, p = learn.old_prob(x, books[0])
    joint = product(np.rint(p[:, FIELDS] * 10000).astype("u2"), cuts)
    tree = trees[0]
    leaves = np.flatnonzero(tree.tree_.children_left < 0)
    ids.extend([joint, np.searchsorted(leaves, tree.apply(x[:, :71]))])
    for model, quant in trees[1:]:
        forecast = model.predict(x[:, : model.n_features_in_])
        ids.append(quant.predict(forecast))
    return np.column_stack(ids).astype("u1"), forecast


def calibrate(context, units):
    folds = []
    for s in BASE:
        data = learn.source("late", M, s)
        ix = prior.span(data[1], M, -2, 0)
        codes, _ = build_ids(data, ix, *context)
        rel, level = prior.truth(data, ix)
        folds.append((codes, rel, level, level / data[2][[0, 2, 0]]))
    codes, rel, level, norm = map(np.vstack, zip(*folds))
    y = prior.task(rel, level)
    n = np.zeros((len(CODES), 32), "i4")
    raw = np.zeros((len(CODES), 32, 9), "i4")
    adj = np.zeros((len(CODES), N, 32, 3, 3), "i4")
    cut = GATES[None, :, :] / units[:, [0, 2, 0], None]
    for a, tag in enumerate(codes.T):
        n[a] = np.bincount(tag, minlength=32)
        for q, answer in enumerate(y.T):
            raw[a, :, q] = np.bincount(tag, weights=answer, minlength=32)
        for f in range(3):
            pos = rel[:, f]
            word = tag[pos]
            score = norm[pos, f]
            for k in range(32):
                v = np.sort(score[word == k])
                adj[a, :, k, f] = len(v) - np.searchsorted(v, cut[:, f, :], side="left")
    # Existing calibration counts for all original July decision arms must match.
    with np.load(HERE.parent / "decision" / "folds" / (M + ".npz")) as old:
        common = [CODES.index(k) for k in OLD[:6] + CODES[-4:]]
        for key, x in (("n", n), ("raw", raw)):
            np.testing.assert_array_equal(old[key], x[common])
    with np.load(TRANSFER / "counts.npz") as frozen:
        for k in ("U", "P", "Q"):
            np.testing.assert_array_equal(n[CODES.index(k)], frozen[k + "_n"])
    return dict(n=n, raw=raw, adj=adj.reshape(len(CODES), N, 32, 9))


def measure(context, d):
    size = len(d["t"])
    prediction = np.empty((size, 9))
    extra = np.empty((size, 4), "u1")
    level = np.empty((size, 3), "u1")
    month = d["t"].astype("datetime64[s]").astype("datetime64[M]").astype(str)
    for i, s in enumerate(d["names"]):
        u = d["units"][i]
        np.testing.assert_array_equal(u, panel.scale(panel.monthfile("keep-july", s, "2026-04")[0]))
        for m in MONTHS:
            rows = np.flatnonzero(month[i::N] == m) * N + i
            (b, t, _), ix, stamps = panel.retrieve("keep-july", s, m)
            np.testing.assert_array_equal(stamps, d["t"][rows])
            # Frozen April units for every score, including September to November.
            data = b, t, u
            ids, p = build_ids(data, ix, *context)
            np.testing.assert_array_equal(ids[:, : len(OLD)], d["code"][rows])
            extra[rows] = ids[:, len(OLD) :]
            prediction[rows] = p
            rel, mag = prior.truth(data, ix)
            np.testing.assert_array_equal(rel, d["rel"][rows])
            np.testing.assert_array_equal(mag[:, 0].astype("f"), d["future"][rows])
            np.testing.assert_array_equal(mag[:, 1], d["count"][rows])
            level[rows] = (mag[:, :, None] >= GATES).sum(2)
    score = np.column_stack([prediction, prediction.reshape(-1, 3, 3).mean(2)])
    x = score.reshape(-1, N, 12)
    # Zero-origin rank with equal scores assigned the same rank. Higher is better.
    ranks = np.empty_like(x, dtype="u1")
    for j in range(x.shape[-1]):
        ranks[:, :, j] = (x[:, :, None, j] > x[:, None, :, j]).sum(2)
    mask = level[:, 0] + 4 * level[:, 1] + 16 * level[:, 2]
    return dict(ids=extra, rank=ranks, gate=mask)


def main():
    with np.load(HERE.parent / "mix.npz") as mix:
        cuts = mix["late_cuts"][mix["late_periods"].tolist().index(M)]
    books = freeze.load()
    trees = prior.fit_trees("late", M)
    print("July decision trees reconstructed", flush=True)
    context = (books, cuts, trees)
    d = archive()
    cal = calibrate(context, d["units"])
    print("May-June reader counts reproduced", flush=True)
    fields = measure(context, d)
    np.savez_compressed(HERE / "decisions.npz", arms=CODES, assets=d["names"], **cal, **fields)
    print("Saved", len(d["t"]), "market-hours", flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
