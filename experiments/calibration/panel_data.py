"""Load the seven timestamped V1 direct-hour heads on an identical UTC grid."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIELD = next(
    p
    for ancestor in ROOT.parents
    for p in (ancestor, ancestor / "field")
    if (p / "engine" / "market.py").is_file()
)
sys.path.insert(0, str(FIELD))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD) / _sub)) if (Path(FIELD) / _sub).is_dir() else None
from engine.codec import predicted_cdf
from engine.market import CACHE, GATE
from study import stats as stats

ARMS = ("word", "base", "raw_word", "raw", "shape", "soft", "candle")
PRIMARY = (("word", "base"), ("raw_word", "raw"))
OTHERS = (
    ("word", "raw"),
    ("word", "shape"),
    ("word", "soft"),
    ("word", "candle"),
    ("base", "candle"),
    ("raw", "candle"),
)
GROUPS = {"client": "2025-08", "cohort": "2025-08", "early": "2024-08"}
OUT = CACHE / "lab_calibration"


@dataclass
class Panel:
    t: np.ndarray
    assets: np.ndarray
    actual: np.ndarray
    probs: dict
    upper: dict
    twcrps: dict
    members: dict

    @property
    def y(self):
        return np.where(np.isfinite(self.actual), (self.actual > 1).astype(float), np.nan)


def direct(z, group, arm):
    """Recover two survival probabilities, verify the first against issued p."""
    p = z["p__" + arm]
    if group == "client":
        q = z["pars__" + arm]
        out = predicted_cdf(q, np.array([1.0, 2.0])).reshape(p.T.shape + (2,)).transpose(1, 0, 2)
    else:
        q = z["params__" + arm]
        out = predicted_cdf(
            q.reshape(-1, *q.shape[-2:]).transpose(1, 0, 2), np.array([1.0, 2.0])
        ).reshape(p.shape + (2,))
    if not np.allclose(out[..., 0], p, atol=2.0e-6, equal_nan=True):
        raise ValueError("Reconstructed probability mismatch")
    return out[..., 1]


def load(group):
    start = np.datetime64(GROUPS[group], "M")
    arrays = {}
    assets = None
    for j in range(12):
        m = str(start + j)
        path = (
            CACHE / "evaluation" / m / "client-transformer.npz"
            if group == "client"
            else CACHE / group / "forecasts" / m / "v1.npz"
        )
        with np.load(path) as z:
            if assets is None:
                assets = z["assets"]
            if not np.array_equal(assets, z["assets"]):
                raise ValueError("Asset order changed")
            lo = int((start + j).astype("datetime64[s]").astype("i8"))
            hi = int((start + j + 1).astype("datetime64[s]").astype("i8"))
            t = z["t"]
            if not np.array_equal(t, np.arange(lo, hi - 3899, 3600)):
                raise ValueError("Expected every eligible UTC hour")
            actual = z["y"].astype("d")
            mask = np.isfinite(actual)
            if not np.allclose(
                actual, z["actual"][..., 0].astype("d") / GATE, atol=1.0e-6, equal_nan=True
            ):
                raise ValueError("Outcome outside common units")
            row = dict(actual=actual)
            for a in ARMS:
                p = z["p__" + a]
                if not np.array_equal(np.isfinite(p), mask) or not np.all(
                    (0 <= p[mask]) & (p[mask] <= 1)
                ):
                    raise ValueError("Different settlement coverage")
                row["p__" + a] = p
                seeds = (
                    z["probs__" + a].transpose(1, 2, 0) if group == "client" else z["seeds__" + a]
                )
                if not np.allclose(seeds.mean(-1), p, atol=1.0e-6, equal_nan=True):
                    raise ValueError("Seed average mismatch")
                row["seeds__" + a] = seeds
                row["tail__" + a] = z["tail__" + a]
                if a in ("word", "base"):
                    row["upper__" + a] = direct(z, group, a)
            row["t"] = t
            for k, v in row.items():
                arrays.setdefault(k, []).append(v)
    flat = {k: np.concatenate(v) for k, v in arrays.items()}

    def key(name):
        return {k.split("__")[1]: v for k, v in flat.items() if k.startswith(name + "__")}

    return Panel(
        flat["t"], assets, flat["actual"], key("p"), key("upper"), key("tail"), key("seeds")
    )
