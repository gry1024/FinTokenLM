"""Static task definitions and archived rows. NumPy is the only replay dependency."""

from __future__ import annotations
import os
import sys
from pathlib import Path

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
ATTN = HERE.parent
ROOT = ATTN.parent
FOLDS = HERE / "folds"
sys.path.insert(0, str(ROOT.parent))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT.parent) / _sub)) if (Path(ROOT.parent) / _sub).is_dir() else None
import numpy as np
from meaning.attention.common import REVISIONS, FIELDS, months

GROUPS = ("late", "first")
OLD = ("W", "V", "C", "H", "S", "D")
CODES = (*OLD, "joint", "T", "P", "A")
GATES = np.array([[50.0, 100.0, 200.0], [300.0, 600.0, 1200.0], [25.0, 50.0, 100.0]])
TASKS = ("RV", "N", "J")
SEED = 302


def archive(g):
    with np.load(REVISIONS / (g + ".npz")) as f:
        names = f["assets"].tolist()
        t = f["t"].astype("i8")
        asset = f["asset"]
        rel = np.unpackbits(f["labels"], axis=1, count=66)[:, FIELDS].astype(bool)
        old = f["codes"][:, [f["arms"].tolist().index(k) for k in OLD]]
    with np.load(ROOT / "absolute" / (g + ".npz")) as f:
        np.testing.assert_array_equal(t, f["t"])
        np.testing.assert_array_equal(asset, f["asset"])
        stock = f["units"]
        levels = np.stack((f["volatility"][1], f["trades"][1]), axis=1)
        magnitude = (levels[:, :, None] >= GATES[:2]).sum(2)
    with np.load(ATTN / (g + ".npz")) as f:
        extra = f["extra"]
        medium = (f["flags"][:, None] & (1 << np.arange(5, 8))) > 0
    with np.load(ATTN / "mix.npz") as f:
        joint = f[g + "_code"]
        cuts = f[g + "_cuts"]
        periods = f[g + "_periods"]
    N = len(t)
    t = np.r_[t, extra[:, 0]]
    asset = np.r_[asset, extra[:, 1]]
    restored = np.zeros((len(extra), 6), "u1")
    restored[:, [0, 4, 2, 3]] = extra[:, 2:6]
    old = np.column_stack((np.vstack([old, restored]), joint))
    month = months(t)
    np.testing.assert_array_equal(np.unique(month), periods)
    return dict(
        names=names,
        periods=periods,
        t=t,
        asset=asset,
        month=month,
        stock=stock,
        known=np.arange(len(t)) < N,
        rel=rel,
        magnitude=magnitude,
        old=old,
        cuts=cuts,
        medium=medium,
    )
