"""Read-only packet sources and offline event definitions. NumPy only."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from meaning.revision.read import solve, DATA as REVISIONS

ARMS = ("W", "S", "C", "H")
GROUPS = ("blind", "late", "first")
NAMES = ["前半波动集中", "后半波动集中", "前半成交繁忙", "后半成交繁忙", "先涨后跌", "先跌后涨"]
TEXT = [
    "前半小时的 15 秒收益平方和大于后半两倍",
    "后半小时的 15 秒收益平方和大于前半两倍",
    "前半小时的成交笔数大于后半两倍",
    "后半小时的成交笔数大于前半两倍",
    "前半上涨、后半下跌，两段幅度都超过门槛",
    "前半下跌、后半上涨，两段幅度都超过门槛",
]


def events(stats):
    """V1, V2 in squared bp, N1, N2 in trades, R1, R2 in historical 5-min units."""
    a, b, c, d, r, s = stats.astype("d", copy=False).T
    tol = 64*np.finfo(float).eps*np.maximum(a, b)
    threshold = np.sqrt(6.)
    return np.column_stack((
        a-2*b > tol, b-2*a > tol, c > 2*d, d > 2*c,
        (r > threshold) & (s < -threshold), (r < -threshold) & (s > threshold),
    )).astype("u1")


def original(group):
    if group != "blind":
        with np.load(REVISIONS / (group+".npz")) as f:
            cols = [f["arms"].tolist().index(k) for k in ARMS]
            return f["assets"].tolist(), f["t"].astype("i8"), f["asset"], f["codes"][:, cols]
    from proof.read import load
    meta, z = load("blind")
    with np.load(HERE.parent / "data/december.npz") as f, np.load(HERE.parent / "challenge/december.npz") as q:
        ids = np.column_stack((f["codes"][:, 3:5], q["C"], q["H"]))
        assert all(np.array_equal(z[k], f[k]) for k in ("t", "asset"))
        return meta["assets"], f["t"].astype("i8"), f["asset"], ids


def reader(count, yes):
    """Use the same ridge penalty and same 4-decimal precision as the original tables."""
    return np.rint(10000*solve(count, yes)).astype("<u2")


def issue(arm_count, arm_yes):
    return {k: reader(c,y) for k,c,y in zip(ARMS,arm_count,arm_yes)}
