"""Rebuild per-month sufficient statistics from existing local archives. One CPU worker."""

from __future__ import annotations
import sys
import time
import resource
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[4]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from meaning.attention.decision.settings import (
    archive,
    CODES,
    FOLDS,
    GROUPS,
    SEED,
    FIELDS,
    GATES,
    OLD,
    REVISIONS,
)
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.cluster import KMeans
from cohort import panel
from engine.market import BASE

from meaning.attention.mix_fit import product
from meaning.revision import learn


def xdata(data, j):
    b, t, u = data
    x, hand = learn.design(b, t, u, j)
    history = j[:, None] + np.arange(-11, 1)
    physical = np.column_stack(
        [
            np.full(len(j), u[0]),
            np.full(len(j), u[2]),
            np.sqrt((b[history, 11] ** 2).sum(1)),
            b[history, 4].sum(1),
            b[history, 12].max(1),
        ]
    )
    return np.column_stack([x, physical.astype("f")]), hand


def truth(data, j):
    b, t, u = data
    ix = j[:, None] + np.arange(2, 14)
    assert np.all(t[ix[:, -1]] == t[j] + 3900)
    rel = learn.targets(b, u, j)[:, FIELDS].astype(bool)
    a = np.column_stack([np.sqrt((b[ix, 11] ** 2).sum(1)), b[ix, 4].sum(1), b[ix, 12].max(1)])
    return rel, a


def task(rel, level):
    return (rel[:, :, None] & (level[:, :, None] >= GATES)).reshape(-1, 9)


def span(t, m, offset, next_offset):
    left, right = panel.date(m, offset), panel.date(m, next_offset)
    idx = np.flatnonzero((t >= left) & (t + 3900 <= right))
    assert t[idx[0]] == left and t[idx[-1]] + 3900 == right
    return idx


def training(g, m):
    xs = []
    ys = []
    for sym in BASE:
        data = learn.source(g, m, sym)
        j = span(data[1], m, -3, -2)
        xs.append(xdata(data, j)[0])
        ys.append(task(*truth(data, j)))
    return np.vstack(xs), np.vstack(ys)


def fit_trees(g, m):
    x, y = training(g, m)
    tree = DecisionTreeRegressor(max_leaf_nodes=32, min_samples_leaf=256, random_state=SEED)
    tree.fit(x[:, :71], y)
    out = [tree]
    for count in (71, 76):
        model = ExtraTreesRegressor(
            n_estimators=32,
            max_leaf_nodes=128,
            min_samples_leaf=128,
            max_features=0.5,
            n_jobs=1,
            random_state=SEED,
        )
        model.fit(x[:, :count], y)
        p = model.predict(x[:, :count])
        quant = KMeans(n_clusters=32, n_init=1, max_iter=50, random_state=SEED, algorithm="lloyd")
        quant.fit(p)
        out.append((model, quant))
    return out


def encode(data, j, lex, models, trees, cuts):
    x, hand = xdata(data, j)
    ids, soft = learn.encode(x[:, :71], hand, lex, models)
    old = ids[:, [learn.ARMS.index(k) for k in OLD]]
    joint = product(np.rint(soft[0][:, FIELDS] * 10000).astype("u2"), cuts)
    tree = trees[0]
    leaves = np.flatnonzero(tree.tree_.children_left < 0)
    newer = [np.searchsorted(leaves, tree.apply(x[:, :71]))]
    for model, quant in trees[1:]:
        p = model.predict(x[:, : model.n_features_in_])
        newer.append(quant.predict(p))
    return np.column_stack([old, joint, *newer]).astype("u1"), p


def ranks(t, asset, p):
    stamps, h = np.unique(t, return_inverse=True)
    grid = np.full((len(stamps), 16), -1.0)
    grid[h, asset] = p
    return (grid[h] < p[:, None]).sum(1)


def measure(g, k, d, lex, models, trees):
    """Recover decision codes and absolute magnitude bins. Censored rows have no labels."""
    m = d["periods"][k]
    rows = np.flatnonzero(d["month"] == m)
    t = d["t"][rows]
    asset = d["asset"][rows]
    known = d["known"][rows]
    unit = np.ones((16, 3))
    ids = np.zeros((len(t), len(CODES)), "u1")
    scores = np.zeros((len(t), 9))
    peak = np.zeros(len(t), "u1")
    for i, s in enumerate(d["names"]):
        use = np.flatnonzero(asset == i)
        if not len(use):
            continue
        data, _, _ = panel.retrieve("revision-" + g, s, m)
        b, tt, u = data
        unit[i] = u[[0, 2, 0]]
        np.testing.assert_allclose(unit[i, :2] * [np.sqrt(12), 12], d["stock"][k, i])
        ix = np.searchsorted(tt, t[use])
        np.testing.assert_array_equal(tt[ix], t[use])
        # All members use the same right-aligned feature transform. Cut the
        # final two restorable rows at the issue time even in this rebuild.
        ids[use], scores[use] = encode(data, ix, lex, models, trees, d["cuts"][k])
        selected = use[known[use]]
        rel, mag = truth(data, ix[known[use]])
        actual = rows[selected]
        np.testing.assert_array_equal(rel, d["rel"][actual])
        np.testing.assert_array_equal(mag >= GATES[:, 1], d["medium"][actual])
        peak[selected] = (mag[:, 2, None] >= GATES[2]).sum(1)
        for v, j in zip(use[~known[use]], ix[~known[use]]):
            truncated = (b[: j + 1], tt[: j + 1], u)
            check, p = encode(truncated, np.array([j]), lex, models, trees, d["cuts"][k])
            np.testing.assert_array_equal(check[0], ids[v])
            np.testing.assert_allclose(p[0], scores[v], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(ids[known, :7], d["old"][rows[known]])
    np.testing.assert_array_equal(
        ids[~known][:, [0, 2, 3, 4, 6]], d["old"][rows[~known]][:, [0, 2, 3, 4, 6]]
    )
    ordering = np.column_stack([scores, scores.reshape(-1, 3, 3).mean(2)])
    rank = np.column_stack([ranks(t, asset, z) for z in ordering.T]).astype("u1")
    assert rank.max() < 16
    packed = rank[:, ::2] | (rank[:, 1::2] << 4)
    return unit, dict(extra=ids[~known][:, [1, 5]], ids=ids[:, -3:], rank=packed, peak=peak)


def counts(g, k, d, lex, models, trees, unit):
    m = d["periods"][k]
    pool = []
    for sym in BASE:
        data = learn.source(g, m, sym)
        j = span(data[1], m, -2, 0)
        ids, _ = encode(data, j, lex, models, trees, d["cuts"][k])
        rel, level = truth(data, j)
        standardized = level / data[2][[0, 2, 0]]
        pool.append((ids, rel, level, standardized))
    ids, rel, level, standardized = map(np.vstack, zip(*pool))
    y = task(rel, level)
    n = np.zeros((len(CODES), 32), "i4")
    raw = np.zeros((*n.shape, 9), "i4")
    # Positive relative labels, arranged by magnitude in local units.
    # The recipient's M-4 unit is the only market-specific input to the table.
    cut = GATES[None, :, :] / unit[:, :, None]
    scaled = np.zeros((len(CODES), 16, 32, 3, 3), "i4")
    for a, key in enumerate(ids.T):
        n[a] = np.bincount(key, minlength=32)
        for q, values in enumerate(y.T):
            raw[a, :, q] = np.bincount(key, weights=values, minlength=32)
        for f in range(3):
            present = rel[:, f]
            memberships = key[present]
            values = standardized[present, f]
            for w in range(32):
                local = np.sort(values[memberships == w])
                scaled[a, :, w, f] = len(local) - np.searchsorted(local, cut[:, f, :], side="left")
    with np.load(REVISIONS / "fit" / (m + ".npz")) as prev:
        old = prev["n"][[prev["fields"].tolist().index(s) for s in OLD]]
        np.testing.assert_array_equal(n[: len(OLD)], old)
    assert (raw.sum(1) == raw[0].sum(0)).all()
    assert (scaled.sum(2) == scaled[0].sum(1)).all()
    return dict(n=n, raw=raw, scaled=scaled.reshape(len(CODES), 16, 32, 9))


def fit(g, names):
    d = archive(g)
    FOLDS.mkdir(exist_ok=True)
    for k, m in enumerate(d["periods"]):
        if names and m not in names:
            continue
        if not names and (FOLDS / (m + ".npz")).is_file():
            continue
        tic = time.monotonic()
        lex = panel.lexicon(learn.ORIGIN[g], m)
        models = learn.load_fit(m)
        trees = fit_trees(g, m)
        train = time.monotonic() - tic
        print(g, m, "trained", round(train, 2), flush=True)
        unit, query = measure(g, k, d, lex, models, trees)
        cal = counts(g, k, d, lex, models, trees, unit)
        path = FOLDS / (m + ".npz")
        np.savez_compressed(path, month=m, markets=d["names"], arms=CODES, **query, **cal)
        print(
            g,
            m,
            "fit",
            round(train, 2),
            "all",
            round(time.monotonic() - tic, 2),
            "peak MiB",
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
            "KiB",
            path.stat().st_size // 1024,
            flush=True,
        )


if __name__ == "__main__":
    for g in GROUPS:
        fit(g, sys.argv[1:])
