"""Common event-time panels, economic labels and standard continuous controls."""

from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.fields import series
from engine.market import BASE, NEW, GATE, CACHE, utc
from engine.relay import CLIENTS
from engine.codec import GRID
from exp.window import calendar, combine, coarse, date, PATH


def definition(period, role):
    if period == "blind":
        return (NEW if role == "client" else BASE), utc("2026-12-02T01:00"), utc("2026-12-31")
    elif period == "dev":
        return (CLIENTS if role == "client" else BASE), utc("2026-11-01"), utc("2026-12-01")
    return (CLIENTS if role == "client" else BASE), date(period), date(period, 1)


def inputs(period, role, sym):
    if period == "dev":
        return series(sym)
    if period == "blind":
        return series(sym, "blind" if role == "client" else "senders")
    return calendar(sym, period)


def different_targets(b, ix, u):
    # These realized paths never go to the learner. Units are basis points
    # for all price quantities. The last channel is the number of trades.
    future = b[ix[:, None] + np.arange(2, 14)]
    minute = np.linalg.norm(future[:, :, 3], axis=1)
    five = np.linalg.norm(future[:, :, 0], axis=1)
    curve = np.column_stack([np.zeros(len(ix)), np.cumsum(future[:, :, 0], axis=1)])
    drawdown = np.max(np.maximum.accumulate(curve, axis=1) - curve, axis=1)
    return dict(
        minute=minute,
        five=five,
        drawdown=drawdown,
        width=np.ptp(curve, axis=1),
        low=curve.min(1),
        high=curve.max(1),
        net=curve[:, -1],
        activity=future[:, :, 4].sum(1),
        notional=future[:, :, 5].sum(1),
    )


def panel(period, role, step=3600):
    assets, start, stop = definition(period, role)
    t = np.arange(start, stop - 3899, step)
    batch = []
    for sym in assets:
        raw = inputs(period, role, sym)
        b, stamp, u = raw
        ix = np.searchsorted(stamp, t)
        piece = coarse(raw, ix, t)
        piece[0].update(different_targets(b, ix, u))
        batch.append(piece)
    return combine(t, assets, batch)


def harvest(data, names, schema):
    x = np.asarray(data)

    def value(col):
        return x[..., list(names).index(col)]

    def rv(k):
        return np.log(value("rv" + str(k)) + 0.10)

    def minute(k):
        return np.log(value("min" + str(k)) + 0.10)

    if schema == "level":
        columns = [rv(t) for t in (12, 72, 288)]
    elif schema == "minute":
        columns = [minute(t) for t in (12, 72, 288)]
    elif schema == "loghar":
        columns = [rv(t) for t in (1, 3, 12, 72, 288)] + [value("utc" + str(t)) for t in range(5)]
    elif schema == "loghar_count":
        columns = [rv(t) for t in (1, 3, 12, 72, 288)] + [value("utc" + str(t)) for t in range(5)]
        columns.extend([np.log(value("count" + str(t)) + 0.1) for t in (1, 3, 12, 72, 288)])
    else:
        raise ValueError(schema)
    return np.stack([np.ones_like(columns[0]), *columns], axis=-1).astype("d")


class LogHAR:
    """Linear realized-volatility benchmarks.

    Fit pooled log regressions with an intercept; use the following calibration
    month's empirical error law to turn them into survival forecasts.
    """

    def __init__(self, x, y, names, t, last, finish, schema):
        tr = t + 3900 <= last
        cal = (t >= last) & (t + 3900 <= finish)
        self.names = list(names)
        self.schema = schema
        f = harvest(x, names, schema)
        p = f[tr].reshape(-1, f.shape[-1])
        self.beta = np.linalg.lstsq(p, np.log(y[tr].ravel() + 0.10), rcond=None)[0]
        self.res = np.sort((np.log(y[cal] + 0.10) - f[cal] @ self.beta).ravel())

    def predict(self, x, grid=GRID):
        y = harvest(x, self.names, self.schema) @ self.beta
        z = np.log(GATE * grid + 0.10) - y[..., None]
        p = 1.0 - np.searchsorted(self.res, z, side="right") / len(self.res)
        if grid[-1] == GRID[-1]:
            p[..., -1] = 0.0
        return p.astype("f")


def past(period):
    if period == "blind":
        path = CACHE / "fields" / "dense.npz"
        last, finish = utc("2026-11-01"), utc("2026-12-01")
    elif period == "dev":
        path = CACHE / "fields" / "dense.npz"
        last, finish = utc("2026-10-01"), utc("2026-11-01")
    else:
        path = PATH / period / "train.npz"
        last, finish = date(period, -1), date(period)
    return path, last, finish
