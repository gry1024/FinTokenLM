"""Month-local pairs selected solely from observable histories."""

from __future__ import annotations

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
from engine.market import BASE
from engine.relay import CLIENTS
from exp.window import date
from language.tape import elementary, rolling


def markets(group):
    return CLIENTS if group == "client" else panel.test_names(group)


def feed(group, sym, m, train=False):
    """Return 6+ hours of observations by the first scored origin, plus fold units."""
    if not train and group != "client":
        raw = panel.retrieve(group, sym, m)
        return None if raw is None else raw[0]
    if train and sym not in BASE:
        raise ValueError("fit only on the original training symbols")
    data = panel.home(group) / "year"
    period = np.datetime64(m, "M")
    with np.load(data / f"{sym}-{period - 4}.npz") as h:
        scale = panel.scale(h["b"])
    parts, stamps = [], []
    for j in [-3, -2, -1] if train else [-1, 0]:
        with np.load(data / f"{sym}-{period + j}.npz") as h:
            part = np.s_[-372:] if not parts else np.s_[:]
            parts.append(h["b"][part])
            stamps.append(h["t"][part])
    return np.vstack(parts), np.concatenate(stamps), scale


def origins(t, m, train=False):
    start = date(m, -2 if train else 0)
    last = min(int(t[-1]), date(m, 0 if train else 1))
    return np.flatnonzero((t >= start) & (t + 1200 <= last) & (t % (1200 if train else 300) == 0))


def ipd(b, u):
    return elementary(b[:, 11] / u[0], b[:, 0] / u[0], b[:, 4] / u[2], b[:, 12] / u[0])


CALIPERS = np.array([1.50, 1.20, 1.20, 1.35, 0.35, 0.35])
FIELDS = [
    "trades_5_ratio",
    "trades_60_ratio",
    "rv_60_ratio",
    "rv_360_ratio",
    "path_rms",
    "endpoint_gap",
]


def past(b, t, u, ix):
    """Last hour's cumulative path is in own hour-RV units. No target in match keys."""
    codes = ipd(b[ix], u).astype(np.int32)
    keep = np.flatnonzero((codes[:, 0] > 0) & (codes[:, 1] > 0))
    i = ix[keep]
    v60 = np.sqrt(rolling(b[:, 11].astype(float) ** 2, 12)[i].clip(1e-14))
    v360 = np.sqrt(rolling(b[:, 11].astype(float) ** 2, 72)[i].clip(1e-14))
    xc = np.column_stack([b[i, 4], rolling(b[:, 4], 12)[i], v60, v360])
    path = np.cumsum(b[i[:, None] + np.arange(-11, 1), 0], axis=1) / v60[:, None]
    key = codes[keep] @ np.array([16 * 14, 14, 1]) + (t[i] % 86400 // 21600) * (48 * 16 * 14)
    return key, keep, t[i], xc, path


def match(b, t, u, ix):
    """Exact I,P,D and 6h UTC session. Greedy one-to-one by increasing distance."""
    key, keep, stamp, xc, path = past(b, t, u, ix)
    perm = np.argsort(key, kind="stable")
    cuts = np.r_[0, np.flatnonzero(np.diff(key[perm])) + 1, len(key)]
    matches = []
    tally = np.zeros(9, int)
    tally[0] = len(keep)
    for begin in cuts[:-1][np.diff(cuts) > 1]:
        end = np.searchsorted(cuts, begin, "right")
        group = perm[begin : cuts[end]]
        ii, jj = np.triu_indices(len(group), 1)
        a, c = group[ii], group[jj]
        good = stamp[c] - stamp[a] >= 2 * 86400
        a, c = a[good], c[good]
        tally[1] += len(a)
        if len(a):
            matches.append(np.column_stack([a, c]))
    if not matches:
        return np.empty((0, 2), int), np.empty((0, 6)), tally
    a, c = np.vstack(matches).T
    for k in range(4):
        good = np.maximum(xc[a, k], xc[c, k]) <= CALIPERS[k] * np.minimum(xc[a, k], xc[c, k])
        a, c = a[good], c[good]
        tally[k + 2] = len(a)
    gap = path[a] - path[c]
    d = np.column_stack([np.sqrt(np.mean(gap**2, axis=1)), np.abs(gap[:, -1])])
    good = (d <= CALIPERS[4:]).all(1)
    a, c, d = a[good], c[good], d[good]
    tally[6] = len(a)
    ratios = np.maximum(xc[a], xc[c]) / np.minimum(xc[a], xc[c])
    distances = np.column_stack([np.log(ratios) / np.log(CALIPERS[:4]), d / CALIPERS[4:]])
    selected = []
    used = np.zeros(len(keep), bool)
    for k in np.argsort(np.sum(distances**2, axis=1), kind="stable"):
        if not (used[a[k]] or used[c[k]]):
            selected.append(k)
            used[a[k]] = used[c[k]] = True
    tally[7] = len(selected)
    tally[8] = np.sum((distances[selected] <= 0.75).all(1))
    return keep[np.column_stack([a, c])[selected]], np.column_stack([ratios, d])[selected], tally


if __name__ == "__main__":
    for m in panel.periods("cohort")[:2]:
        tt = []
        for s in CLIENTS:
            b, t, u = feed("client", s, m)
            ix = origins(t, m)
            pairs, delta, total = match(b, t, u, ix)
            print(m, s, len(ix), total.tolist(), flush=True)
            tt.append(total)
        print("Total", np.sum(tt, 0))
