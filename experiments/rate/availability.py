"""Post-screen weighting and missingness checks. Never impute an unobserved label."""

import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from rate.data import ROOT, load, paths, periods
from rate.decision import GROUPS, read
from rate.evaluate import write
from rate.replay import replay
from rate.study import AXES, replicate, three

CHECK = ("none", "C", "S22", "P3", "P4", "P5", "F44", "S33", "H", "W")


def panel(g):
    base = None
    masks = []
    clocks = []
    loss = []
    for m in periods(g):
        _, folder = paths(g, m)
        d = load(folder / "evaluation.npz")
        current = d["assets"].tolist()
        if base is None:
            base = current
        if current != base:
            raise ArithmeticError("asset order must be harmonized")
        clocks.append(d["t"])
        ok = d["valid"]
        masks.append(ok)
        v = np.stack([replay(folder, k, d["side"], ok.sum(1)) for k in CHECK], axis=1)
        full = np.zeros((*ok.shape, len(CHECK), 2))
        full[ok] = np.square(v - d["y"][:, None, :])
        loss.append(full)
    return np.concatenate(clocks), np.concatenate(masks), np.concatenate(loss)


def summarize(group):
    t, valid, loss = panel(group)
    base = {r["name"]: r for r in read(group, "scores")}
    n = valid.sum(0)
    origin = (t - t[0]) // 3600
    masks = {
        "primary": valid,
        "clock_equal": valid / valid.sum(1)[:, None],
        "asset_equal": valid / n.clip(1),
        "complete_assets": valid & valid.all(0),
        "after_168_prior": valid & (valid.cumsum(0) > 168),
    }
    for rule, weight in masks.items():
        unit = weight > 0
        series = np.zeros((int(origin[-1]) + 1, len(CHECK), 2))
        series[origin] = np.einsum("ta,tajk->tjk", weight, loss)
        x = replicate(series, 168)
        gain = three(100 * (1 - x / x[:, :1]))
        for j, name in enumerate(CHECK):
            if rule == "primary" and abs(gain[0, j, 2] - float(base[name]["mean"])) > 1e-8:
                raise ArithmeticError("full-clock replay changed")
            row = {
                "group": group,
                "rule": rule,
                "name": name,
                "markets": int(unit.any(0).sum()),
                "hours": int(unit.any(1).sum()),
                "rows": int(unit.sum()),
            }
            for i, axis in enumerate(AXES):
                row[axis] = gain[0, j, i]
            diff = gain[:, j, 2] - gain[:, 1, 2]
            row["mean_diff_C"] = diff[0]
            row["lo"], row["hi"] = np.quantile(diff[1:], [0.025, 0.975])
            yield row


if __name__ == "__main__":
    with threadpool_limits(1):
        write(ROOT / "availability.csv", [r for group in GROUPS for r in summarize(group)])
