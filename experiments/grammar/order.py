"""Examine label order independently of the last symbol and the bag of labels.

Fixed logistic probe with no symbol-specific or future-dependent covariates.
The recipient set is independent of the training set. No tuning on this panel.
"""

from __future__ import annotations
from pathlib import Path
import sys, argparse, time, gc

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from scipy.sparse import csr_matrix
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from context.learn import producers, development, interval
from grammar import conditional_table as tables
from cohort.observations import Panel
from cohort.panel import specs, lexicon, periods, retrieve, test_names, home
from development.source import historical
from study.evidence import inputs, definition
from study.stats import paired, decisive, write, holm
from engine.market import GATE, CACHE, BASE, save, NEW
from language.lexicon import Lexicon
from exp.window import PERIODS

SEEDS = (47, 131, 509)
CODES = ("w", "vol", "shape")
MODE = ("last", "bag", "positions", "next") + tuple(f"random{i}" for i in SEEDS)
REG = 8.0
ROOT = CACHE / "ordered"


def source(group, m, s):
    if group == "early":
        return historical(group, m, s, "train")[0]
    return development(m, s)


def names(group):
    if group == "blind":
        return NEW
    if group == "client":
        return definition("2026-02", "client")[0]
    return test_names(group)


def visible(group, m, s):
    if group in ("blind", "client"):
        raw = inputs(m, "client", s)
        _, lo, hi = definition(m, "client")
        return raw, lo, hi
    d = retrieve(group, s, m)
    if d is None:
        return None
    return d[0], int(d[-1][0]), int(d[-1][-1]) + 3900


def gather(group, m, training, cuts=None):
    lex = Lexicon() if m == "blind" else lexicon(group, m)
    spec = specs(group, m)
    label = producers(m) if training else names(group)
    step = 1200 if training else 3600
    fields = []
    for j, s in enumerate(label):
        if training:
            raw = source(group, m, s)
            lo, hi = interval(m, -2), interval(m, 0)
        else:
            entry = visible(group, m, s)
            if entry is None:
                continue
            raw, lo, hi = entry
        every = tables.issue(raw, lo - 3300, hi, 300, lex, spec)
        ix = np.flatnonzero((every["t"] >= lo) & (every["t"] % step == 0))
        idx = ix[:, None] + np.arange(-11, 1)
        if idx.min() < 0 or np.any(every["t"][idx[:, 0]] != every["t"][ix] - 3300):
            raise ValueError("missing context")
        b = {k: every[k][ix] for k in ("r", "speed", "short", "y", "t")}
        b.update({k: every[k][idx] for k in CODES})
        b["j"] = np.full(len(ix), j)
        fields.append(b)
    z = {k: np.concatenate([b[k] for b in fields]) for k in fields[0]}
    if training:
        cuts = {k: np.quantile(z[k], np.arange(1, n) / n) for k, n in (("speed", 8), ("short", 4))}
    z["h"] = sum(
        a * np.searchsorted(cuts[k], z[k]).astype("i4") for a, k in [(4, "speed"), (1, "short")]
    )
    z["r"] = z["r"].astype("i4")
    return z, cuts


def design(data, tag, mode, train=False):
    r = data["r"]
    h = data["h"]
    n = len(r)
    ix = []
    val = []
    width = 0

    def block(code, k, scale=1.0):
        nonlocal width
        loc = code.reshape(n, -1).astype("i4")
        ix.append(width + loc)
        width += k
        val.extend([scale] * loc.shape[1])

    block(r, 32)
    block(h, 32)
    block(r * 32 + h, 1024, 0.5)
    if mode != "state":
        w = data[tag].astype("i4")
        if mode.startswith("random"):
            rng = np.random.default_rng((int(mode[6:]), int(train)))
            w = w.copy()
            w[:, :11] = rng.permuted(w[:, :11], axis=1)
        block(w[:, -1], 32)
        if mode != "last":
            block(w[:, :11], 32, 1.0 / np.sqrt(11))
        if mode not in ("bag", "last"):
            block(w[:, :11] + np.arange(11) * 32, 11 * 32)
        if mode == "next" or mode.startswith("random"):
            block(32 * w[:, :11] + w[:, 1:], 1024, 0.5 / np.sqrt(11))
    col = np.column_stack(ix).ravel()
    row = np.arange(0, len(col) + 1, len(val), dtype="i4")
    mat = csr_matrix((np.tile(val, n), col, row), shape=(n, width))
    mat.sum_duplicates()
    return mat


def fit(x, y):
    y = np.asarray(y, dtype="d")
    rate = y.mean()
    offset = np.log(rate / (1.0 - rate))
    totals = x.sum(axis=0).A1
    # Diagonal preconditioning is only a change of optimizer coordinates.
    scale = 1.0 / np.sqrt(8.0 + np.r_[totals, len(y)] * rate * (1 - rate))

    def obj(w):
        v = w * scale
        f = x @ v[:-1] + v[-1] + offset
        err = expit(f) - y
        loss = np.logaddexp(0.0, (1.0 - 2.0 * y) * f).sum() + 0.5 * REG * (v[:-1] @ v[:-1])
        g = np.r_[x.T @ err + REG * v[:-1], err.sum()]
        return loss, g * scale

    ans = minimize(
        obj,
        np.zeros(x.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 900, "ftol": 2e-10, "gtol": 1e-6},
    )
    if not ans.success:
        print(ans.message, np.max(abs(ans.jac)), flush=True)
    v = ans.x * scale
    v[-1] += offset
    return v


def run(group, m):
    out = ROOT / group / (m + ".npz")
    if out.exists():
        return
    start = time.perf_counter()
    train, cuts = gather(group, m, True)
    dest, testcuts = gather(group, m, False, cuts)
    t, row = np.unique(dest["t"], return_inverse=True)
    assets = names(group)

    def view(v):
        z = np.full((len(t), len(assets)), np.nan)
        z[row, dest["j"]] = v
        return z

    z = dict(t=t, y=view(dest["y"]), assets=assets)
    for tag in CODES:
        for mode in ("state",) + MODE if tag == "w" else ("last", "bag", "positions", "next"):
            key = tag + "__" + mode if mode != "state" else "state"
            weight = fit(design(train, tag, mode, train=True), train["y"])
            x = design(dest, tag, mode)
            z["p__" + key] = view(expit(x @ weight[:-1] + weight[-1]))
            z["coef__" + key] = weight
    save(out, **z)
    print(
        "stored",
        group,
        m,
        len(train["t"]),
        len(dest["t"]),
        round(time.perf_counter() - start, 1),
        flush=True,
    )


def report(group):
    months = ["blind"] if group == "blind" else periods(group)
    entries = {}
    for mi, m in enumerate(months):
        with np.load(ROOT / group / (m + ".npz")) as z:
            for k in z.files:
                if k in ("t", "y") or k.startswith("p__"):
                    entries.setdefault(k.removeprefix("p__"), []).append(z[k])
            entries.setdefault("month", []).append(np.full(len(z["t"]), mi))
    d = {k: np.concatenate(v) for k, v in entries.items()}
    labels = d.pop("y")
    t = d.pop("t")
    ix = d.pop("month")
    losses = {k: (v - labels) ** 2 for k, v in d.items()}
    losses["random"] = np.mean([losses["w__random" + str(s)] for s in SEEDS], axis=0)
    out = dict(
        n=int(np.isfinite(labels).sum()), loss={k: np.nanmean(v) for k, v in losses.items()}, pairs={}
    )
    main = [("w__next", k) for k in ("w__bag", "random", "w__positions")]
    extra = [
        ("w__next", k)
        for k in ("state", "w__last", "shape__next", "vol__next", *["w__random" + str(s) for s in SEEDS])
    ]
    extra += [("w__bag", "w__last"), ("w__last", "state"), ("w__positions", "w__bag")]
    for a, b in main + extra:
        key = a + "/" + b
        q = out["pairs"][key] = paired(losses[a], losses[b], t)
        q["by_month"] = [
            100 * (1 - np.nanmean(losses[a][ix == j]) / np.nanmean(losses[b][ix == j]))
            for j in range(len(months))
        ]
        if b in d:
            sel = np.isfinite(labels)
            q["decisions"] = decisive(d[a][sel], d[b][sel], labels[sel] * 2, 10.0, 0.5)
        print(
            group, a, b, round(q["percent"], 4), np.round(q["blocks"]["168"]["percent"], 3), flush=True
        )
    records = [out["pairs"][a + "/" + b] for a, b in main]
    for x, p in zip(records, holm([v["blocks"]["168"]["p"] for v in records])):
        x["holm"] = p
    write(ROOT / (group + ".json"), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="+", choices=["blind", "client", "cohort", "early"])
    p.add_argument("--periods", nargs="+")
    a = p.parse_args()
    with threadpool_limits(1):
        for g in a.groups:
            for m in a.periods or (["blind"] if g == "blind" else periods(g)):
                run(g, m)
            if not a.periods:
                report(g)
