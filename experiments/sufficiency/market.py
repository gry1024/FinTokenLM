"""Strictly public training and evaluation months for the lexical experiment."""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIELD = next(
    p for d in ROOT.parents for p in (d, d / "field") if (p / "src/engine/market.py").is_file()
)
sys.path.insert(0, str(FIELD))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD) / _sub)) if (Path(FIELD) / _sub).is_dir() else None

from cohort import panel
from engine.market import BASE as BASE, CACHE
from engine.relay import CLIENTS
from exp.window import date
from language.tape import prepare

GROUPS = ["client", "cohort", "early"]


def symbols(g):
    return CLIENTS if g == "client" else panel.test_names(g)


def data(g, s, m, training=False):
    if not training and g != "client":
        result = panel.retrieve(g, s, m)
        if result is None:
            return None
        return result[0], result[1]
    period = np.datetime64(m, "M")
    year = panel.home(g) / "year"

    def load(j):
        with np.load(year / f"{s}-{period + j}.npz") as z:
            return z["b"], z["t"]

    b, t = load(-4)
    u = panel.scale(b)
    if training:
        start = date(m, -3)
        extra, clock = load(-3)
        step = 300
    else:
        start = date(m)
        b, t = load(-1)
        extra, clock = load(0)
        step = 3600
    b, t = np.vstack([b[-372:], extra]), np.r_[t[-372:], clock]
    ix = np.flatnonzero((t >= start) & (t % step == 0) & (t + 3900 <= t[-1]))
    return (b, t, u), ix


def history(observations, ix, lex):
    b, t, u = observations
    x, k, a, c = prepare(b, t, u)
    _, _, _, w, _ = lex.encode(x, k)
    return x, k, c, w


def issued(g, m):
    path = (
        CACHE / "evaluation" / m / "client-transformer.npz"
        if g == "client"
        else CACHE / g / "forecasts" / m / "v1.npz"
    )
    with np.load(path) as z:
        if not np.array_equal(z["assets"], symbols(g)):
            raise ValueError("symbol order changed")
        return z["t"], z["p__word"], z["y"]


def job(g, m, tag):
    return ROOT / "work" / f"{g}-{m}-{tag}.npz"
