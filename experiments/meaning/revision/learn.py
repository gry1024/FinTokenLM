"""Train monthly 32-state encoders on the original 16 development assets, CPU only.
The evaluation panels are never read by this module.
"""

from __future__ import annotations
from pathlib import Path
import time, sys, argparse
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from engine.market import BASE, CACHE, save
from engine.codec import assign
from language.tape import prepare
from language.lexicon import network, standard, project, centroids
from cohort import panel
from meaning.revision.obtain import months, PANEL
from meaning.portable import quantize
from meaning.read import REG

PATH = CACHE / "revision-fit"
OUTPUT = HERE / "results"
ORIGIN = {"late": "cohort", "first": "early"}
ARMS = ("W", "S", "C", "H", "B", "F", "V", "D")
SIZES = np.array([8, 5, 3, 3, 3])
WEIGHT = np.tile(np.repeat(1 / SIZES, SIZES), 3).astype("f")
FACTOR = np.sqrt(WEIGHT / WEIGHT.mean())
WINDOWS = ((1, 0), (3, 0), (12, 1))


def source(g, month, s):
    # M-4 determines units. M-3 learns words. M-2 and M-1 calibrate the reader.
    raw = []
    for i in (-4, -3, -2, -1):
        file = panel.home(ORIGIN[g]) / "year" / f"{s}-{np.datetime64(month, 'M') + i}.npz"
        with np.load(file) as f:
            raw.append((f["b"], f["t"]))
    return (*[np.concatenate(x) for x in zip(*raw)], panel.scale(raw[0][0]))


def design(b, t, u, j):
    x, k, _, _ = prepare(b, t, u)
    ix = j[:, None] + np.arange(-11, 1)
    move = b[ix, 15]
    rate = b[ix, 4] / u[2]
    prev = rate.mean(1)
    nmove = move.sum(1)
    time_scales = (1, 3, 6, 12)
    extra = [move[:, -s:].mean(1) / 20 for s in time_scales]
    extra += [np.log((rate[:, -s:].mean(1) + 0.2) / (prev + 0.2)) for s in time_scales[:3]]
    c = 4 * np.searchsorted([1, 4, 12, 30, 60, 120, 180], nmove, side="right")
    c += np.searchsorted([0.5, 0.9, 1.5], (rate[:, -3:].mean(1) + 0.2) / (prev + 0.2), side="right")
    h = 4 * np.searchsorted(
        2.0 ** np.array([-2, -1, -0.5, 0, 0.5, 1, 2]),
        np.sqrt(((b[ix, 11] / u[0]) ** 2).mean(1)),
        side="right",
    )
    h += np.searchsorted([0.5, 1, 2], prev, side="right")
    return np.column_stack([x[j], *extra]).astype("f"), np.column_stack([c, h]).astype("u1")


def targets(b, u, j, close=None):
    """For testing, flat moves are decided by actual closes. 1e-8 basis point tolerance
    in old training blocks is far below price tick size, above float64 telescoping error.
    """
    past = j[:, None] + np.arange(-11, 1)
    v0 = np.sqrt(np.mean((b[past, 11] / u[0]) ** 2, axis=1))
    n = b[:, 4].astype("i8")
    n0 = n[past].sum(1)
    twice = int(2 * u[2])
    assert 2 * u[2] == twice
    labels = []
    for width, gap in WINDOWS:
        ii = j[:, None] + gap + np.arange(1, width + 1)
        v = np.sqrt(((b[ii, 11] / u[0]) ** 2).sum(1))
        relative = (v / np.sqrt(width) + 0.1) / (v0 + 0.1)
        labels.extend(relative > threshold for threshold in (0.45, 0.65, 0.85, 1.0, 1.3, 1.6, 2.2, 3.0))
        future = n[ii].sum(1)
        lhs = 100 * (60 * future + 6 * width * twice)
        den = 5 * width * n0 + 6 * width * twice
        labels.extend(lhs > cut * den for cut in (35, 66, 100, 175, 300))
        displacement = b[ii, 0].sum(1)
        body = displacement / u[0] / (v + 0.1)
        up = displacement > 1e-8 if close is None else close[j + gap + width] > close[j + gap]
        labels.extend([body > -0.7, up, body > 0.7])
        q = b[ii, 5] / u[1]
        flow = (b[ii, 6] * q).sum(1) / (q.sum(1) + 0.1)
        labels.extend(flow > v for v in (-0.3, 0, 0.3))
        peak = (b[ii, 12] / u[0]).max(1) / (v + 0.1)
        labels.extend(peak > val for val in (0.3, 0.5, 0.75))
    return np.column_stack(labels).astype("u1")


def samples(g, month, word):
    start, end = (
        (panel.date(month, -3), panel.date(month, -2))
        if word
        else (panel.date(month, -2), panel.date(month, 0))
    )
    rows = []
    for s in BASE:
        b, t, u = source(g, month, s)
        j = np.flatnonzero((t >= start) & (t + 3900 <= end))
        assert t[j[0]] == start and t[j[-1] + 13] == end
        rows.append((*design(b, t, u, j), targets(b, u, j)))
    return tuple(map(np.concatenate, zip(*rows)))


def old_prob(x, lex):
    d = lex.d
    u = ((x[:, :64] - d["xmean"]) / d["xsd"]).clip(-5, 5)
    return u, project(u, d)


def metric_book(p):
    # Apply exactly the evaluation weights, without inverse-variance scaling.
    center = centroids(p * FACTOR)
    return center[np.argsort(center[:, 48])]


def new_prob(x, d):
    z = ((x[:, : len(d["mean"])] - d["mean"]) / d["sd"]).clip(-5, 5)
    return project(z, d)


def fit(g, m, threads=2):
    import torch
    from sklearn.tree import DecisionTreeRegressor

    torch.set_num_threads(threads)
    home = PATH / m
    start = time.monotonic()
    x, _, y = samples(g, m, True)
    lex = panel.lexicon(ORIGIN[g], m)
    if not (home / "B.npz").exists():
        _, p = old_prob(x, lex)
        save(home / "B.npz", book=metric_book(p))
        del p
    print(m, "B", len(x), round(time.monotonic() - start, 1), flush=True)
    for k, dim in (("F", 64), ("V", 71)):
        if (home / (k + ".npz")).exists():
            continue
        start = time.monotonic()
        xx = x[:, :dim]
        mu, sd = standard(xx)
        xx = ((xx - mu) / sd).clip(-5, 5)
        net = network(xx, y, WEIGHT, seed=302, device="cpu")
        c = metric_book(project(xx, net))
        save(home / (k + ".npz"), **net, book=c, mean=mu, sd=sd)
        del xx
        print(m, k, round(time.monotonic() - start, 1), flush=True)
    if not (home / "D.npz").exists():
        start = time.monotonic()
        arb = DecisionTreeRegressor(random_state=302, max_leaf_nodes=32, min_samples_leaf=256)
        arb.fit(x, y * FACTOR)
        d = arb.tree_
        save(
            home / "D.npz",
            left=d.children_left,
            right=d.children_right,
            feature=d.feature,
            threshold=d.threshold,
        )
        print(m, "D", d.n_leaves, round(time.monotonic() - start, 1), flush=True)


def leaves(x, tree):
    l, r = tree["left"], tree["right"]
    node = np.zeros(len(x), dtype=int)
    while True:
        take = np.nonzero(l[node] >= 0)[0]
        if not len(take):
            break
        v = node[take]
        node[take] = np.where(x[take, tree["feature"][v]] <= tree["threshold"][v], l[v], r[v])
    return np.searchsorted(np.flatnonzero(l < 0), node)


def encode(x, hand, lex, models):
    hist, p = old_prob(x, lex)
    w = assign((p - lex.d["center"]) * lex.d["factor"], lex.d["book"])
    s = assign(hist, lex.d["shape"])
    b = assign(p * FACTOR, models["B"]["book"])
    f, v = (new_prob(x, models[k]) for k in ("F", "V"))
    j, k = (assign(prob * FACTOR, models[name]["book"]) for prob, name in ((f, "F"), (v, "V")))
    a = leaves(x, models["D"])
    return np.column_stack([w, s, hand, b, j, k, a]).astype("u1"), (p, v)


def load_fit(m):
    out = {}
    for k in ("B", "F", "V", "D"):
        with np.load(PATH / m / (k + ".npz")) as z:
            out[k] = dict(z)
    return out


def lookup(count, cross):
    # Unpenalised intercept + one-hot ridge. Same solution as meaning.read.reader.
    gram = np.zeros((33, 33), dtype=float)
    gram[1:, 1:] = np.diag(count + REG)
    gram[0, 0] = count.sum()
    gram[0, 1:] = gram[1:, 0] = count
    rhs = np.vstack([cross.sum(0), cross])
    weights = np.linalg.solve(gram, rhs)
    return quantize((weights[0] + weights[1:]).clip(0, 1))


def reader(g, m):
    path = OUTPUT / "fit" / (m + ".npz")
    if path.exists():
        return
    start = time.monotonic()
    x, c, y = samples(g, m, False)
    codes, _ = encode(x, c, panel.lexicon(ORIGIN[g], m), load_fit(m))
    n = np.row_stack([np.bincount(v, minlength=32) for v in codes.T])
    k = np.stack(
        [np.stack([np.bincount(v, weights=a, minlength=32) for a in y.T], axis=-1) for v in codes.T]
    )
    save(path, n=n.astype("i4"), cross=k.astype("i4"), fields=np.array(ARMS))
    print(m, "reader", len(x), round(time.monotonic() - start, 1), flush=True)


def run(g, m):
    if not (PATH / m / "D.npz").exists():
        fit(g, m)
    reader(g, m)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--group", choices=PANEL, nargs="+", default=list(PANEL))
    p.add_argument("--months", nargs="*")
    a = p.parse_args()
    with threadpool_limits(2):
        for g in a.group:
            for m in months(g)[4:]:
                if a.months and m not in a.months:
                    continue
                run(g, m)
