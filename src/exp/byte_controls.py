"""One-byte location/spread controls with no data or project dependencies.

Pass the SAME pre-cutoff curves (possibly stress-augmented) to each fit.
book = fit(train, grid, mode='tree')
ids = encode(book, forecasts)
received = decode(book['table'], ids)
The single-gate control needs no dictionary: q8(p) / 255.
"""

from __future__ import annotations

import numpy as np


def q8(p, preserve=False):
    """Round p to 8 bits, optionally preserve both p >= .1 and p >= .2."""
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("expected a probability")
    code = np.rint(255 * p)
    if preserve:
        # With half-to-even rounding, 25.5 -> 26. The .2 gate needs a correction.
        code = np.where((p < 0.2) & (code >= 51), 50, code)
    return code.astype(np.uint8)


def _xy(z, grid, mode):
    z, grid = np.asarray(z), np.asarray(grid)
    if mode == "gini":
        w = np.diff(grid)
        a = z[:, :-1].astype(float)
        norm2 = (a * a) @ w
        return np.column_stack((np.sqrt(norm2), 1 - norm2 / (a @ w).clip(min=1e-12)))

    def point(level):
        j = (z > level).sum(1)
        i = (j - 1).clip(min=0)
        r = np.arange(len(z))
        a = z[r, i].astype(float)
        h = ((a - level) / (a - z[r, j]).clip(min=1e-12)).clip(0, 1)
        return (grid[i] + h * (grid[j] - grid[i])).clip(min=1e-6)

    m = point(0.5)
    return np.column_stack((np.sqrt(m), np.log(point(1 - 0.9) / m)))


def _bins(x, k, w):
    if np.ptp(x) <= 1e-13:
        return [float(x[0])] * (k - 1), np.full(k, float(x[0]))
    hist, edge = np.histogram(x, 2048, weights=w)
    m = np.cbrt(hist.clip(min=0))
    ok = m > 0
    c = np.interp(
        (np.arange(k) + 0.5) / k * m.sum(),
        (np.cumsum(m) - m / 2)[ok],
        ((edge[1:] + edge[:-1]) * 0.5)[ok],
    )
    for _ in range(35):
        ix = np.searchsorted((c[1:] + c[:-1]) * 0.5, x)
        n = np.bincount(ix, weights=w, minlength=k)
        s = np.bincount(ix, weights=w * x, minlength=k)
        new = np.divide(s, n, out=c.copy(), where=n > 0)
        if np.max(np.abs(new - c)) < 1e-11:
            break
        c = new
    return ((c[1:] + c[:-1]) * 0.5).tolist(), c


def encode(book, laws):
    if not len(laws):
        return np.array([], dtype=np.uint8)
    x = _xy(laws, book["grid"], book["mode"])
    if book["mode"] == "spread":
        hi = np.searchsorted(book["loc"], x[:, 0])
        lo = np.searchsorted(book["scale"], x[:, 1])
        return ((hi << 2) | lo).astype(np.uint8)
    if book["mode"] == "joint":
        c = np.asarray(book["centers"])
        xy = x * np.column_stack((np.ones(len(x)), 0.25 * x[:, 0]))
        return np.concatenate(
            [
                (np.square(c).sum(1) - 2 * xy[i : i + 2048] @ c.T).argmin(1)
                for i in range(0, len(x), 2048)
            ]
        ).astype(np.uint8)
    a = x.astype(np.float32)
    f, cut, left, right, code = map(np.asarray, book["tree"])
    node = np.zeros(len(x), dtype=int)
    while (f[node] >= 0).any():
        j = np.flatnonzero(f[node] >= 0)
        h = node[j]
        node[j] = np.where(a[j, f[h]] <= cut[h], left[h], right[h])
    return code[node].astype(np.uint8)


def decode(table, ids):
    a = np.asarray(ids)
    if a.dtype.kind not in "iu" or ((a < 0) | (a > 255)).any():
        raise ValueError("expected integer IDs 0..255")
    return np.asarray(table)[a]


def fit(laws, grid, mode="tree", gate_weight=0.0, seed=712):
    """Modes spread: independent 6+2 bits, tree/gini: two-input CART, joint: k-means."""
    g, z = np.asarray(grid, dtype=float), np.asarray(laws)
    if mode not in {"spread", "tree", "gini", "joint"} or not 0 <= gate_weight < 1:
        raise ValueError("invalid encoder mode or gate weight")
    x = _xy(z, g, mode)
    book = dict(mode=mode, grid=g.tolist())
    if mode == "spread":
        book["loc"], loc = _bins(x[:, 0], 64, np.ones(len(x)))
        book["scale"], scale = _bins(x[:, 1], 4, x[:, 0] ** 2)
    elif mode == "joint":
        from sklearn.cluster import MiniBatchKMeans

        xy = x * np.column_stack((np.ones(len(x)), 0.25 * x[:, 0]))
        c = (
            MiniBatchKMeans(
                256, batch_size=3072, max_iter=100, n_init=3, random_state=seed, reassignment_ratio=0.001
            )
            .fit(xy)
            .cluster_centers_
        )
        book["centers"] = c.tolist()
    else:
        from sklearn.tree import DecisionTreeRegressor

        w = (1 - gate_weight) * np.diff(g)
        if gate_weight:
            w[np.flatnonzero(g == 1)[0]] += gate_weight
        tree = DecisionTreeRegressor(max_leaf_nodes=256, random_state=seed).fit(
            x, z[:, :-1] * np.sqrt(w)
        )
        t = tree.tree_
        code = np.cumsum(t.feature < 0) - 1
        book["tree"] = [
            v.tolist() for v in (t.feature, t.threshold, t.children_left, t.children_right, code)
        ]
    idx = encode(book, z)
    if mode in ("tree", "gini"):
        np.testing.assert_array_equal(idx, code[tree.apply(x)])
    count = np.bincount(idx, minlength=256)
    table = np.zeros((256, len(g)))
    np.add.at(table, idx, z)
    table /= count.clip(min=1)[:, None]
    empty, used = np.flatnonzero(count == 0), np.flatnonzero(count > 0)
    if len(empty):
        if mode == "spread":
            hi, lo = np.divmod(np.arange(256), 4)
            d = np.column_stack((loc[hi], scale[lo]))
            d /= d.std(axis=0).clip(min=1e-8)
        elif mode == "joint":
            d = c
        else:
            d = np.arange(256)[:, None]
        near = np.square(d[empty, None] - d[used]).sum(-1).argmin(1)
        table[empty] = table[used[near]]
    book.update(table=table.tolist(), count=count.tolist())
    return book
