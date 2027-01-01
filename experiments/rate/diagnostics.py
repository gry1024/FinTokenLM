"""Audit aggregation, cost and physical workload. These summaries don't change selection."""

import csv
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from rate.data import ORIGINAL, ROOT, load, paths, periods
from rate.decision import GROUPS, read
from rate.evaluate import MATCH, REFERENCES, write
from rate.study import AXES, replicate


def check(group):
    """Compare independently recomputed scores and costs to all overlapping dispatch arms."""
    path = ORIGINAL / group
    with open(path / "scores.csv") as f:
        original = {r["name"]: r for r in csv.DictReader(f)}
    with open(path / "costs.csv") as f:
        sizes = {r["name"]: r for r in csv.DictReader(f) if r["period"] == "all"}
    scores = {r["name"]: r for r in read(group, "scores")}
    old_keys = (
        "bits",
        "hours",
        "observations",
        "risk",
        "speed",
        "risk_gain",
        "speed_gain",
        "gain",
        "top3_risk",
        "top3_speed",
    )
    our_keys = (
        "bits",
        "origins",
        "rows",
        "risk_brier",
        "speed_brier",
        "risk",
        "speed",
        "mean",
        "risk_top3",
        "speed_top3",
    )
    for key, reference in {**MATCH, **REFERENCES}.items():
        current = scores[key]
        official = original[reference]
        sizes0 = sizes[reference]
        max_delta = max(
            abs(float(current[k]) - float(official[s])) for k, s in zip(our_keys, old_keys)
        )
        costs = [
            int(current[k]) - int(sizes0[v])
            for k, v in zip(
                ("wire", "reader0", "reader1", "shared", "total"),
                ("payload", "reader0", "reader1", "shared", "all_bytes"),
            )
        ]
        if max_delta > 1e-8 or any(costs):
            raise ArithmeticError((group, key, max_delta, costs))
        yield {
            "group": group,
            "name": key,
            "reference": reference,
            "rows": int(current["rows"]),
            "max_delta": max_delta,
            "cost_delta": max(map(abs, costs)),
        }


def hits(group):
    """Paired expected positives per 100 hours. Preserve empty UTC hours at month ends."""
    controls = ["none", "C", "W", "P3", "P4", "S22", "F44", "S23", "S32", "S33", "S55", "H"]
    names = ["P5", *controls]
    origins = []
    scans = []
    for m in periods(group):
        data = load(paths(group, m)[1] / "metrics.npz")
        origins.append(data["t"])
        index = [data["methods"].tolist().index(k) for k in names]
        scans.append(data["results"][index, :, :, 3].transpose(1, 0, 2))
    t = np.concatenate(origins)
    h = (t - t[0]) // 3600
    v = np.zeros((h[-1] + 1, len(names) + 1, 2))
    v[h, :-1] = np.concatenate(scans)
    v[h, -1] = 1.0
    x = replicate(v, 168)
    paired = 100 * (x[:, :1] - x[:, 1:-1]) / x[:, -1:]
    lo, hi = np.quantile(paired[1:], [0.025, 0.975], axis=0)
    for i, k in enumerate(controls):
        for j, axis in enumerate(AXES[:2]):
            yield {
                "group": group,
                "comparison": k,
                "axis": axis,
                "p5": 100 * x[0, 0, j] / x[0, -1, j],
                "control": 100 * x[0, i + 1, j] / x[0, -1, j],
                "extra_per_100h": paired[0, i, j],
                "lower": lo[i, j],
                "upper": hi[i, j],
            }


def geometry(group):
    """Separate squared distance to C and its signed correlation with C's residual."""
    scores = {r["name"]: r for r in read(group, "scores")}
    for key, entry in scores.items():
        for axis in AXES[:2]:
            base = float(scores["none"][axis + "_brier"])
            c = float(scores["C"][axis + "_brier"])
            delta = c - float(entry[axis + "_brier"])
            delta2 = float(entry[axis + "_dist"])
            yield {
                "group": group,
                "name": key,
                "axis": axis,
                "gain_diff": 100 * delta / base,
                "squared_distance": -100 * delta2 / base,
                "alignment": 100 * (delta + delta2) / base,
            }


if __name__ == "__main__":
    with threadpool_limits(1):
        for name, fn in [("agreement", check), ("reviews", hits), ("decomposition", geometry)]:
            write(ROOT / (name + ".csv"), [item for g in GROUPS for item in fn(g)])
