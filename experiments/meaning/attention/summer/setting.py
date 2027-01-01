"""Study constants and the fixed July sender archive. NumPy only."""

from __future__ import annotations

from pathlib import Path
import os
import sys

for k in (
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
import numpy as np
from meaning.attention.decision.settings import GATES, FIELDS, TASKS

TRANSFER = HERE.parents[1] / "transfer"
M = "2026-07"
MONTHS = ["2026-08", "2026-09", "2026-10", "2026-11"]
OLD = ["W", "V", "C", "H", "S", "D", "U", "P", "Q"]
EXTRAS = ["joint", "T", "Prob", "Abs"]
CODES = OLD + EXTRAS
QUESTIONS = [q + str(int(v)) for family, q in enumerate(TASKS) for v in GATES[family]]
N = 29
MINE = 15


def archive():
    with np.load(TRANSFER / "hours.npz") as z:
        names = z["assets"]
        sym = z["asset"]
        t = z["t"].astype("i8")
        roster = np.unique(sym)
        assert len(roster) == N
        assert np.all(sym.reshape(-1, N) == roster)
        stamp = np.unique(t)
        assert np.array_equal(stamp.repeat(N), t)
        assert len(stamp) == 2924
        rows = z["codes"][:, [z["arms"].tolist().index(k) for k in OLD]]
        rel = np.unpackbits(z["labels"], count=66, axis=1)[:, FIELDS].astype(bool)
        return dict(
            code=rows,
            stamp=stamp,
            t=t,
            names=names[roster],
            units=z["units"][roster],
            previous=z["vol"][:, 0],
            future=z["vol"][:, 1],
            count=z["num"][:, 1],
            rel=rel,
        )
