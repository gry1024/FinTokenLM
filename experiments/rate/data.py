"""Fold sources and evaluation records. Only this module reads exchange-derived inputs."""

from __future__ import annotations

import sys
from pathlib import Path
from time import process_time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from cohort.panel import periods
from dispatch import run as dispatch
from engine.market import CACHE, save

ROOT = CACHE / "lab_refs_rate"
ORIGINAL = CACHE / "dispatch"


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def vintage(group):
    return "early" if group == "early" else "modern"


def paths(group, m):
    return ROOT / vintage(group) / m, ROOT / group / m


def prepare_source(group, m, lex, ctrl):
    directory, _ = paths(group, m)
    for part in ("vocab", "cal"):
        f = directory / (part + ".npz")
        if f.exists():
            continue
        began = process_time()
        segments = []
        a, b = (-3, -2) if part == "vocab" else (-2, 0)
        start, close = dispatch.interval(m, a), dispatch.interval(m, b)
        for sym in dispatch.producers(m):
            if part == "vocab" and group == "early":
                raw = dispatch.historical(group, m, sym, "vocab")[0]
            else:
                raw = dispatch.source(group, m, sym)
            z = dispatch.observe(raw, start, close - 3899, 300, lex, ctrl, keep_specialists=True)
            row = {k: z[k] for k in ("side", "p", "specialists")}
            if part == "cal":
                row["y"] = dispatch.settle(raw, z["t"])[1]
            segments.append(row)
        data = {k: np.concatenate([r[k] for r in segments]) for k in segments[0]}
        save(f, **data, seconds=process_time() - began)


def prepare_evaluation(group, m, lex, ctrl):
    _, folder = paths(group, m)
    file = folder / "evaluation.npz"
    if file.exists():
        return
    source = ORIGINAL / group / (m + ".npz")
    with np.load(source) as z:
        t, assets, valid = z["t"], z["assets"], z["valid"]
        side = z["side"][valid].astype("i4")
        y = z["y"][valid]
        assert np.array_equal(y, z["outcomes"][valid] > [1.0, 1.75])
        recorded = z["p__raw"][valid]
    began = process_time()
    p = np.full((*valid.shape, 2), np.nan)
    specialist = np.full_like(p, np.nan)
    states = np.full_like(p, -1, dtype="i4")
    for j, sym in enumerate(assets):
        entry = dispatch.visible(group, m, str(sym))
        if entry is None:
            continue
        raw, start, close = entry
        d = dispatch.observe(raw, start, close - 3899, 3600, lex, ctrl, keep_specialists=True)
        ii = np.searchsorted(t, d["t"])
        if not np.array_equal(t[ii], d["t"]):
            raise ArithmeticError("timestamp mismatch")
        p[ii, j] = d["p"]
        specialist[ii, j] = d["specialists"]
        states[ii, j] = d["side"]
    if not np.array_equal(np.isfinite(p).all(-1), valid):
        raise ArithmeticError("unmatched unavailable rows")
    if not np.array_equal(states[valid], side) or not np.array_equal(
        p[valid].astype("f"), recorded
    ):
        raise ArithmeticError("official projection mismatch")
    save(
        file,
        p=p[valid],
        specialists=specialist[valid],
        t=t,
        assets=assets,
        valid=valid,
        side=side,
        y=y,
        seconds=process_time() - began,
    )


def prepare(group, m):
    lex, ctrl = dispatch.model(group, m)
    prepare_source(group, m, lex, ctrl)
    prepare_evaluation(group, m, lex, ctrl)


if __name__ == "__main__":
    import resource

    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        group = sys.argv[1]
        for m in sys.argv[2:] or periods(group):
            prepare(group, m)
            print(group, m, resource.getrusage(0).ru_maxrss, flush=True)
