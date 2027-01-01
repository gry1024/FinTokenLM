"""Calendar folds. Calendar boundaries belong to the first origin, not to a trade record."""

from __future__ import annotations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
import json
from engine.market import CACHE, BASE, NEW, GATE, save, utc
from engine.fields import targets, series, values
from field_words.physical import extract, field

PERIODS = [str(np.datetime64("2025-08", "M") + j) for j in range(12)]
PATH = CACHE / "walk"
PATH.mkdir(exist_ok=True, parents=True)


def date(month, delta=0):
    return utc(str(np.datetime64(month, "M") + delta) + "-01")


def calendar(asset, period, train=False):
    n = np.datetime64(period, "M")
    records = []
    clocks = []
    for j in range(-4, 0 if train else 1):
        with np.load(CACHE / "year" / f"{asset}-{n + j}.npz") as z:
            records.append(z["b"])
            clocks.append(z["t"])
    b = np.vstack(records)
    t = np.concatenate(clocks)
    u = np.median(records[0][1:, [11, 5, 4]], axis=0)
    hourly = np.linalg.norm(records[0][12:, 11].reshape(-1, 12), axis=1)
    u[0] = max(u[0], 0.05, 0.5 * np.median(hourly) / np.sqrt(12))
    u[1:] = np.maximum(u[1:], 1.0)
    return b, t, u


def coarse(panel, ix, clock):
    b, t, u = panel
    if not np.array_equal(t[ix], clock) or not np.array_equal(t[ix + 13], clock + 3900):
        raise RuntimeError("non-contiguous market")
    x, names, families = values(b, t, u)
    f, c, _, _ = extract(field(b), ix, clock, u[0])
    aux = np.column_stack([f, c]).astype("f")
    y = targets(b, ix, u)
    ret = b[ix[:, None] + np.arange(2, 14), 0]
    return dict(x=x[ix], y=y, aux=aux, returns=ret), u, names, families


def combine(c, assets, items):
    table = {k: np.stack([a[0][k] for a in items], axis=1) for k in items[0][0]}
    return dict(
        t=c,
        assets=np.array(assets),
        u=np.array([a[1] for a in items]),
        names=np.array(items[0][2]),
        groups=np.array(items[0][3]),
        **table,
    )


def training(period):
    path = PATH / period / "train.npz"
    if path.is_file():
        return path
    c = np.concatenate(
        [np.arange(date(period, k), date(period, k + 1) - 3899, 1200) for k in (-3, -2, -1)]
    )
    items = []
    for a in BASE:
        asof = calendar(a, period, True)
        items.append(coarse(asof, np.searchsorted(asof[1], c), c))
    save(path, **combine(c, BASE, items))
    return path


def evaluation(period, step=3600):
    if period == "blind":
        a, b, assets = utc("2026-12-02T01:00"), utc("2026-12-31"), NEW
    elif period == "november":
        a, b, assets = utc("2026-11-01"), utc("2026-12-01"), BASE
    else:
        a, b, assets = date(period), date(period, 1), BASE
    c = np.arange(a, b - 3899, step)

    def rows(asset):
        if period == "blind":
            return series(asset, "blind")
        if period == "november":
            return series(asset)
        return calendar(asset, period)

    items = []
    for sym in assets:
        d = rows(sym)
        items.append(coarse(d, np.searchsorted(d[1], c), c))
    return combine(c, assets, items)
