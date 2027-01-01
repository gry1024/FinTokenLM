"""Run locked annual comparisons. Inputs are read only. Write day totals locally."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
FIELD = next(p for d in HERE.parents for p in [d, d / "field"] if (p / "src/engine/market.py").exists())
sys.path.insert(0, str(FIELD))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD) / _sub)) if (Path(FIELD) / _sub).is_dir() else None

from cohort import panel
from context import levels
from engine.market import BASE, CACHE
from engine.relay import CLIENTS

if __package__:
    from .reader import fit
else:
    from reader import fit

REFS = {
    "ipd": "base",
    "ipdw": "word",
    "x": "raw",
    "xw": "raw_word",
    "shape": "shape",
    "soft": "soft",
    "candle": "candle",
}


def year(group, m, symbol, is_train):
    """Load only the required complete months with 31h of history."""
    n = np.datetime64(m, "M")

    def read(j):
        with np.load(panel.home(group) / "year" / f"{symbol}-{n + j}.npz") as z:
            return z["b"], z["t"]

    unit = panel.scale(read(-4)[0])
    start = -2 if is_train else 0
    b, t = read(start - 1)
    buf = [(b[-372:], t[-372:])]
    for j in range(start, 0 if is_train else 1):
        buf.append(read(j))
    return np.vstack([v[0] for v in buf]), np.concatenate([v[1] for v in buf]), unit


def trained(group, month):
    markets = (year(group, month, s, True) for s in BASE)
    return fit(month, markets, panel.lexicon(group, month), panel.specs(group, month))


def archive(group, m):
    path = (
        CACHE / "evaluation" / m / "client-transformer.npz"
        if group == "client"
        else CACHE / group / "forecasts" / m / "v1.npz"
    )
    with np.load(path) as z:
        syms = list(z["assets"])
        if group == "client" and syms != list(CLIENTS):
            raise ValueError("different client panel")
        t = z["t"]
        y = z["y"]
        refs = {k: z["p__" + v] for k, v in REFS.items()}
    return syms, t, y, refs


def assess(reader, group, month):
    syms, t, y, refs = archive(group, month)
    ok = np.isfinite(y)
    markets = []
    for j, symbol in enumerate(syms):
        if not ok[:, j].any():
            continue
        raw = (
            year(group, month, symbol, False)
            if group == "client"
            else panel.retrieve(group, symbol, month)[0]
        )
        b, stamp, u = raw
        ix = np.searchsorted(stamp, t[ok[:, j]])
        actual = levels.hourly_y((b[:, 11] / u[0]).astype("f")[:, None], ix)
        if not np.array_equal(actual > 1, y[ok[:, j], j] > 1):
            raise ValueError("archived and reconstructed alarm differ")
        markets.append((raw, ix))
    begin = time.perf_counter()
    p = reader.predict_many(markets)
    seconds = time.perf_counter() - begin
    mask = ok.T
    times = np.broadcast_to(t, mask.shape)[mask]
    hit = y.T[mask] > 1.0
    p.update({k: v.T[mask] for k, v in refs.items()})
    print("n", len(hit), "predict", round(seconds, 2), flush=True)
    return times, hit, p, seconds


def daily(times, hit, prob):
    """Only additive sufficient statistics for Brier comparisons and block resampling."""
    days, pos = np.unique(times // 86400, return_inverse=True)
    weights = np.bincount(pos)
    loss = np.column_stack([np.bincount(pos, weights=(v - hit) ** 2) for v in prob.values()])
    return dict(
        day=days,
        n=weights,
        hits=np.bincount(pos, weights=hit).astype("i8"),
        names=np.asarray(list(prob)),
        loss=loss,
        forecast=np.array([v.sum() for v in prob.values()]),
    )


def one(group, m):
    start = time.perf_counter()
    model = trained(group, m)
    print(
        "fit",
        m,
        "n",
        model.n,
        "wall",
        round(time.perf_counter() - start, 1),
        "maxRSS_MB",
        round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        flush=True,
    )
    t, y, p, elapsed = assess(model, group, m)
    stats = daily(t, y, p)
    np.savez_compressed(
        HERE / "work" / f"{group}-{m}.npz",
        **stats,
        train=model.n,
        fit=json.dumps(model.seconds),
        size=json.dumps(model.bytes),
        predict=elapsed,
    )


def aggregate(group, months):
    rows = []
    for m in months:
        with np.load(HERE / "work" / f"{group}-{m}.npz") as z:
            rows.append(dict(z))
    result = dict(names=rows[0]["names"], months=months)
    for key in ("n", "hits", "loss", "day"):
        result[key] = np.concatenate([r[key] for r in rows])
    for key in ("forecast", "train", "fit", "size", "predict"):
        result[key] = np.stack([r[key] for r in rows])
    np.savez_compressed(HERE / f"{group}.npz", **result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["client", "cohort", "early"])
    parser.add_argument("--month")
    args = parser.parse_args()
    months = panel.periods(args.group)
    (HERE / "work").mkdir(exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        for m in [args.month] if args.month else months:
            if m not in months:
                raise ValueError("outside the agreed calendar")
            if not (HERE / "work" / f"{args.group}-{m}.npz").is_file():
                one(args.group, m)
        if not args.month:
            aggregate(args.group, months)


if __name__ == "__main__":
    main()
