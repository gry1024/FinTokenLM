"""Read the existing rolling teacher and local V1 forecasts. No network or model training."""

from __future__ import annotations

import sys
from pathlib import Path
import resource
from time import process_time
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
FIELD = next(
    r for a in HERE.parents for r in (a, a / "field") if (r / "src/engine/market.py").is_file()
)
sys.path.insert(0, str(FIELD))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD) / _sub)) if (Path(FIELD) / _sub).is_dir() else None
from engine.market import BASE, GATE, save, CACHE
from engine.codec import assign
from language.lexicon import project
from language.tape import rolling, raw_features
from context.levels import score, encode
from cohort.panel import home, periods, lexicon, specs, store, scale
from exp.window import date
from grammar.order import visible

# Local scratch deliberately kept separate from all official experiments.
STORAGE = HERE / "cache"
STAMP = 3600
H = 168
GROUPS = ("client", "cohort", "early")


def raw(s, group, m, predict):
    """Incoming side feed. Training never opens the test month."""
    if s not in BASE:
        raise KeyError(s)
    root = home(group) / "year"

    def monthly(offset):
        year_month = np.datetime64(m, "M") + offset
        with np.load(root / f"{s}-{year_month}.npz") as z:
            return z["b"], z["t"]

    unit = scale(monthly(-4)[0])
    history = monthly(-1 if predict else -3)
    # Current state plus seven days for causal historical replacements, and a full day of local inputs.
    pieces = [(history[0][-2450:], history[1][-2450:])]
    pieces.extend(monthly(k) for k in ([0] if predict else [-2, -1]))
    b, t = map(np.concatenate, zip(*pieces))
    if not np.all(np.diff(t) == 300):
        raise ValueError((s, m, "broken sender clock"))
    return b, t, unit


def observe(feed, clocks, lex, ctrl, codes=True):
    """Each position is calculated exclusively from 5-minute rows closed at or before that position."""
    b, t, u = feed
    j = np.searchsorted(t, clocks)
    if j.min() < 287 or not np.array_equal(t[j], clocks):
        raise ValueError("history missing")
    use = slice(j[0] - 287, j[-1] + 1)
    b, t = b[use], t[use]
    if np.any(np.diff(t) != 300):
        raise ValueError("missing local bar")
    j -= j[0] - 287
    x = raw_features(b, u)[0][j]
    h = ((x - lex["xmean"]) / lex["xsd"]).clip(-5, 5).astype("f")
    z = ((project(h, lex) - lex["center"]) * lex["factor"]).astype("f")
    vol = b[:, 11] / u[0]
    n = b[:, 4] / u[2]
    ret = b[:, 0] / u[0]
    value = b[:, 5] / u[1]
    local = []
    for steps in (1, 3, 12, 72, 288):

        def window(x, k=steps):
            return rolling(x, k)[j]

        rv = np.sqrt(window(vol**2).clip(0))
        activity = window(n) / steps
        r = window(ret)
        local.extend(
            [
                np.log(rv / np.sqrt(steps) + 0.06),
                np.log(activity + 0.1),
                np.sign(r),
                np.arcsinh(r / (rv + 0.1)),
                window(value * b[:, 6]) / (window(value) + 0.1),
            ]
        )
    local = np.column_stack(local).astype("f")
    out = dict(x=h, z=z, market=local)
    if codes:
        out.update(
            w=assign(z, lex["book"]).astype("u1"), shape=assign(h, lex["shape"]).astype("u1")
        )
        for k in ("past", "vol", "risk", "ratio", "count"):
            out[k] = encode(ctrl[k], score(ctrl[k], x))
        out["intensity"] = np.floor(16 + 4 * local[:, 0] / np.log(2)).clip(0, 31).astype("u1")
        # Current 5-minute strength relative to the previous six-hour RMS.
        out["relative"] = (
            np.floor(16 + 4 * (local[:, 0] - local[:, 15]) / np.log(2)).clip(0, 31).astype("u1")
        )
        # 3 strength bits + 2 direction bins, fixed in physical coordinates.
        out["direction"] = (
            4 * (out["relative"] // 4) + np.searchsorted([-0.4, 0.0, 0.4], local[:, 3])
        ).astype("u1")
    return out


def settle(feed, clocks):
    b, t, u = feed
    j = np.searchsorted(t, clocks)
    if not np.array_equal(t[j + 13], clocks + 3900):
        raise ValueError("premature label")
    v = (b[:, 11] / u[0]).astype("f").astype("d")
    return np.linalg.norm(v[j[:, None] + np.arange(2, 14)], axis=1).astype("f") / GATE


def senders(group, m, phase):
    train = phase == "fit"
    begin, end = (-2, 0) if train else (0, 1)
    start = date(m, begin)
    close = date(m, end)
    clocks = np.arange(start - H * STAMP, close - 3899, STAMP)
    lex, ctrl = lexicon(group, m).d, specs(group, m)
    values = []
    for s in BASE:
        b = raw(s, group, m, not train)
        v = observe(b, clocks, lex, ctrl)
        if train:
            v["y"] = settle(b, clocks[H:])
        values.append(v)
    data = {k: np.stack([r[k] for r in values], axis=1) for k in values[0]}
    if not train and group == "client":
        ref = CACHE / "combination" / m / "sender.npz"
        with np.load(ref) as q:
            if not np.array_equal(clocks[H:], q["t"]) or not np.array_equal(q["assets"], BASE):
                raise ArithmeticError("sender clock/roster")
            for k in ("w", "shape", "past", "vol", "risk", "ratio", "count"):
                if not np.array_equal(data[k][H:], q["word" if k == "w" else k]):
                    raise ArithmeticError(("misaligned sender code", m, k))
    return dict(t=clocks[H:], **data)


def local_v1(group, m):
    path = (
        CACHE / "evaluation" / m / "client-transformer.npz"
        if group == "client"
        else store(group) / m / "v1.npz"
    )
    with np.load(path) as z:
        t, a, p, y = z["t"], z["assets"], z["p__raw"].astype(float), z["y"]
    if set(a) & set(BASE):
        raise ArithmeticError("overlapping senders/clients")
    ok = np.isfinite(p)
    if not np.array_equal(ok, np.isfinite(y)):
        raise ArithmeticError("coverage")
    return dict(t=t, assets=a, p=p, y=np.where(ok, y > 1.0, np.nan), rv=y, valid=ok)


def receiver(group, m):
    data = local_v1(group, m)
    times = data["t"]
    lex = lexicon(group, m).d
    x = {}
    for i, s in enumerate(data["assets"]):
        available = visible(group, m, str(s))
        mask = data["valid"][:, i]
        if not mask.any():
            continue
        b, lo, hi = available
        c = times[mask]
        if c.min() < lo or c[-1] + 3900 > hi:
            raise ArithmeticError("boundary")
        h = observe(b, c, lex, None, False)
        if not np.array_equal(settle(b, c) > 1.0, data["y"][mask, i]):
            raise ArithmeticError(("unmatched label", s))
        for k, v in h.items():
            if k not in x:
                x[k] = np.zeros((*data["p"].shape, v.shape[1]), dtype="f")
            x[k][mask, i] = v
    return dict(**data, **x)


def read(group, m, part, save_dev=False):
    path = STORAGE / m / (part + ".npz")
    origin = group if part == "receiver" or group == "early" else "client"
    if origin == "client" and path.exists():
        with np.load(path) as z:
            return dict(z)
    result = receiver(group, m) if part == "receiver" else senders(group, m, part)
    if origin == "client" and save_dev:
        save(path, **result)
    return result


if __name__ == "__main__":
    with threadpool_limits(1):
        for m in sys.argv[1:] or periods("client"):
            for k in ("fit", "send", "receiver"):
                tick = process_time()
                x = read("client", m, k, True)
                print(
                    m,
                    k,
                    len(x["t"]),
                    round(process_time() - tick, 2),
                    resource.getrusage(0).ru_maxrss,
                    flush=True,
                )


def candle_sources(group, m, phase, save_dev=False):
    """Mineralize the alternative 1-minute input without changing any trading hours."""
    origin = "early" if group == "early" else "client"
    path = STORAGE / m / ("candle_" + phase + ".npz")
    if origin == "client" and path.exists():
        with np.load(path) as z:
            return dict(z)
    train = phase == "fit"
    begin, end = (-2, 0) if train else (0, 1)
    times = np.arange(date(m, begin) - H * STAMP, date(m, end) - 3899, STAMP)
    lex = lexicon(origin, m).d
    raw_x = []
    alt = []
    for s in BASE:
        b, t, u = raw(s, origin, m, not train)
        j = np.searchsorted(t, times)
        if not np.array_equal(t[j], times):
            raise ArithmeticError("unpaired calendar")
        sl = slice(j[0] - 287, j[-1] + 1)
        x = raw_features(b[sl], u, True)[0][j - j[0] + 287]
        raw_x.append(x)
        alt.append(raw_features(b[sl], u)[0][j - j[0] + 287, 4::16])
    k = np.stack(raw_x, axis=1)
    kd = ((k - lex["kmean"]) / lex["ksd"]).clip(-5, 5).astype("f")
    result = dict(candle=kd, plain_candle=k[..., 4::16], plain=np.stack(alt, axis=1))
    if origin == "client" and save_dev:
        save(path, **result)
    return result
