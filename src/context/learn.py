"""Fit 5-bit single-target and retrospective controls on the vocabulary month.
The next two months are explicitly excluded from the dictionary fits.
"""

from __future__ import annotations
from pathlib import Path
import sys, argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from language.tape import GATE, prepare, rolling
from language.lexicon import Lexicon
from engine.market import CACHE, BASE, SOURCE, utc, save
from engine.fields import series
from exp.window import PERIODS, calendar, date
from study.calendar_training import folder
from context import levels

PATH = CACHE / "combination"
KINDS = ("past", "vol", "risk", "ratio", "count")
MEASURE = ("n", "long", "n6", "minute", "short", "nshort", "acceleration", "rush")


def vocab(period):
    return Lexicon() if period == "blind" else Lexicon(folder(period) / "lexicon.npz")


def interval(period, step):
    if period == "blind":
        return date("2026-12", step)
    return date(period, step)


def development(period, asset):
    return series(asset) if period == "blind" else calendar(asset, period, train=True)


def producers(period):
    return SOURCE if period == "blind" else BASE


def past(a):
    v, m, _, n = a[:, :4].astype("d").T
    rv = lambda q, i: np.log(0.06 + np.sqrt((rolling(q * q, i) / i).clip(0.0)))
    pace = lambda j: np.log(0.1 + rolling(n, j) / j)
    return dict(
        n=pace(12),
        long=rv(v, 72),
        n6=pace(72),
        minute=rv(m, 12),
        short=rv(v, 1),
        nshort=pace(1),
        acceleration=rv(v, 12) - rv(v, 72),
        rush=pace(12) - pace(72),
    )


def targets(a, ix):
    v = a[:, 0].astype("d")
    n = a[:, 3].astype("d")
    y = levels.hourly_y(a, ix)
    low = rolling(n, 12)[ix] / 12
    high = rolling(n, 12)[ix + 13] / 12
    return np.column_stack([y, (high + 0.2) / (low + 0.2), high, low])


def group(period):
    first, end = interval(period, -3), interval(period, -2)
    store = None
    for j, s in enumerate(producers(period)):
        b, t, u = development(period, s)
        ix = np.flatnonzero((t >= first) & (t + 3900 <= end))
        sub = slice(ix[0] - 72, ix[-1] + 14)
        x, _, a, _ = prepare(b[sub], t[sub], u)
        use = ix - ix[0] + 72
        if store is None:
            n = len(producers(period)) * len(ix)
            store = dict(
                x=np.empty((n, 64), "f"), y=np.empty((n, 4), "d"), **{k: np.empty(n) for k in MEASURE}
            )
        sl = slice(j * len(ix), (j + 1) * len(ix))
        store["x"][sl] = x[use]
        store["y"][sl] = targets(a, use)
        for k, o in past(a).items():
            store[k][sl] = o[use]
    return store


def train(period):
    dest = PATH / period
    if (dest / "cuts.npz").is_file():
        return
    lex = vocab(period)
    norm = levels.book_rms(lex.d["book"], lex.d["examples"])
    data = group(period)
    for k in KINDS:
        if (dest / (k + ".npz")).is_file():
            continue
        y = data["y"][:, 1] / 1.75 if k == "count" else data["y"][:, 0]
        spec = levels.fit(data["x"], y, kind="risk" if k == "count" else k, rms=norm)
        save(dest / (k + ".npz"), **spec)
        print(period, k, len(y), int(spec["counts"].min()), int(spec["counts"].max()), flush=True)
    cut = {}
    for k in MEASURE:
        centers = levels._lloyd(data[k])
        cut[k] = (centers[1:] + centers[:-1]) * 0.5
    save(dest / "cuts.npz", **cut)
    print("trained", period, flush=True)


def load(period):
    check = {}
    for k in (*KINDS, "cuts"):
        with np.load(PATH / period / (k + ".npz")) as z:
            check[k] = dict(z)
    return check


if __name__ == "__main__":
    import torch
    from threadpoolctl import threadpool_limits

    p = argparse.ArgumentParser()
    p.add_argument("periods", nargs="*")
    a = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for period in a.periods or PERIODS + ["blind"]:
            train(period)
