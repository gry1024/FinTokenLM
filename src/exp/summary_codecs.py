"""Fit comparison dictionaries from the same calibration forecasts, with identical tail examples."""

from __future__ import annotations
import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from threadpoolctl import threadpool_limits
from exp.frontier import guard, robust
from exp.window import PATH, PERIODS
from exp.byte_controls import fit
from engine.codec import GRID


def build(period):
    folder = PATH / period
    result = folder / "budget.json"
    if result.exists():
        return
    with np.load(folder / "calibration.npz") as z:
        base = z["curves"]
    plus = guard(base)
    config = {k: fit(plus, GRID, mode=k, gate_weight=0.3) for k in ["spread", "joint", "tree", "gini"]}
    config["one_prob"] = robust(base, 256, w=0.30, scale=1.0, scalar=True)
    config["no_guard"] = robust(base, 256, w=0.30, scale=0.0)
    result.write_text(json.dumps(config, separators=(",", ":")))
    print(period, len(base), len(plus), list(config), flush=True)


if __name__ == "__main__":
    with threadpool_limits(2):
        for p in sys.argv[1:] or [*PERIODS, "blind"]:
            build(p)
