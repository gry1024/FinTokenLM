"""Rolling condition-change vocabularies. The test month is unreadable from training().

The data used for U are chronological blocks of twenty fifteen-second cells;
the original minute summaries do not preserve their within-block order.
"""

from __future__ import annotations
import sys, math, argparse, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from threadpoolctl import threadpool_limits
import numpy as np
from engine.market import CACHE, BASE, save, iso
from engine.codec import assign
from exp.window import date
from innovation import teacher
from innovation.order import order
from language.lexicon import standard, Lexicon
from language.tape import prepare
from cohort.panel import home, periods, monthfile, lexicon, scale


def source(group, s):
    if group == "early":
        return "early"
    if group == "cohort" and s not in BASE:
        return "cohort"
    return "detailed"


def cells(group, s, start, end):
    """A five-minute row stamped t contains the twenty cells in [t-300,t)."""
    group = source(group, s)
    start = int(start)
    end = int(end)
    m = np.datetime64(iso(start)[:7], "M")
    values = []
    while date(str(m)) < end:
        path = CACHE / group / "cells" / f"{s}-{m}.npz"
        with np.load(path) as z:
            a = z["g"]
        k0 = int(a[0, 0]) * 15
        i = max(0, (start - k0) // 15)
        j = min(len(a), (end - k0) // 15)
        values.append(a[i:j])
        m += 1
    g = np.vstack(values)
    if not np.array_equal(g[:, 0], np.arange(start // 15, end // 15)):
        raise ValueError(f"15-second history {s}")
    return g


def historical(group, m, s, stage):
    # Only the scale and development months. A test symbol is never passed here.
    if s not in BASE:
        raise KeyError(s)
    n = np.datetime64(m, "M")
    directory = home(group) / "year"

    def read(year_month):
        with np.load(directory / f"{s}-{year_month}.npz") as z:
            return z["b"], z["t"]

    unit = scale(read(n - 4)[0])
    first, last = (-3, -2) if stage == "vocab" else (-2, 0)
    t0, t1 = date(m, first), date(m, last)
    past = read(n + first - 1)
    b = [past[0][-372:]]
    t = [past[1][-372:]]
    for k in range(first, last):
        v, w = read(n + k)
        b.append(v)
        t.append(w)
    b, t = np.vstack(b), np.concatenate(t)
    sel = np.flatnonzero((t >= t0) & (t + 3900 <= t1))
    if not len(sel) or t[-1] != t1 or np.any(np.diff(t) != 300):
        raise RuntimeError(f"development window {s}")
    return (b, t, unit), sel


def predictors(group, s, t, x, c, unit, lex):
    g = cells(group, s, t[0] - 300, t[-1])
    u, _ = order(g, unit)
    h = teacher.physical(c, lex)
    raw = ((x - lex.d["xmean"]) / lex.d["xsd"]).clip(-5, 5)
    return np.column_stack([h, raw, u]).astype("f")


def folder(group, m):
    return home(group) / "condition" / m


def training(group, m):
    lex = lexicon(group, m)
    arrays = []
    events = []
    for s in BASE:
        (b, t, u), j = historical(group, m, s, "vocab")
        # Include a warm-up before the first teaching example.
        x, k, a, c = prepare(b, t, u)
        f = predictors(group, s, t, x, c, u, lex)
        arrays.append(f[j])
        y, names, w = teacher.targets(dict(a=a, c=c), j, lex)
        events.append(y)
    x = np.vstack(arrays)
    del arrays
    mu, sd = standard(x)
    return dict(x=((x - mu) / sd).clip(-5, 5), mu=mu, sd=sd, y=np.vstack(events), w=w, names=names)


def fit(group, m, device="cpu"):
    file = folder(group, m) / "vocabulary.npz"
    if file.exists():
        return
    d = training(group, m)
    print("teacher", group, m, d["x"].shape, flush=True)
    nets = {}
    for seed in teacher.SEEDS:
        nets.update(teacher.train(d, seed, device))
    weights = teacher.fitbooks(d, nets)
    save(file, **{k: d[k] for k in ("mu", "sd", "w", "names")}, **nets, **weights)
    print("vocabulary", m, flush=True)


def encode(z, d):
    """Physical continuous history is a control for extra information in delta."""
    x = ((z - d["mu"]) / d["sd"]).clip(-5, 5)
    result = {"U": x[:, 88:].astype("f2"), "obs": x[:, :24].astype("f2")}
    # Both receive exactly the twelve-block histories used by the teacher.
    vec = teacher.vectors(teacher.distributions(x, d))
    for key in ("order", "delta"):
        soft = (vec[key] - d[key + "_mu"]) * d[key + "_factor"]
        result[key] = assign(soft, d[key + "_book"]).astype("u1")
        result[key + "_soft"] = soft.astype("f2")
    return result


def load_spec(group, m):
    with np.load(folder(group, m) / "vocabulary.npz") as spec:
        return dict(spec)


def aligned(group, m):
    root = folder(group, m) / "input"
    if (root / "ready").exists():
        return
    root.mkdir(parents=True, exist_ok=True)
    lex = lexicon(group, m)
    d = load_spec(group, m)
    times = np.load(home(group) / "walk" / m / "sequence/inputs/time.npy")
    arrays = {}
    for j, s in enumerate(BASE):
        (b, t, u), ix = historical(group, m, s, "train")
        ids = np.searchsorted(t, times[j])
        if not np.array_equal(t[ids], times[j]):
            raise ValueError("training time")
        x, k, a, c = prepare(b, t, u)
        raw = predictors(group, s, t, x, c, u, lex)
        z = encode(raw[ids], d)
        for key, v in z.items():
            if key not in arrays:
                arrays[key] = np.lib.format.open_memmap(
                    root / f"{key}.npy", mode="w+", dtype=v.dtype, shape=(len(BASE), *v.shape)
                )
            arrays[key][j] = v
    for a in arrays.values():
        a.flush()
    (root / "ready").write_text(" ".join(BASE))
    print("aligned", m, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=("client", "early"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--periods", nargs="+")
    p.add_argument("--phase", choices=["both", "teacher", "align"], default="both")
    a = p.parse_args()
    import torch

    torch.set_num_threads(2)
    with threadpool_limits(2):
        for m in a.periods or periods(a.group):
            if a.phase != "align":
                fit(a.group, m, a.device)
            if a.phase != "teacher":
                aligned(a.group, m)
