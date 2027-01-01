"""Exploratory intervention: clip logits while fitting, while evaluating, or both."""

import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from rate.channels import compact_coordinate, odds, protocol
from rate.data import ROOT, load, paths, periods
from rate.decision import GROUPS, read
from rate.evaluate import write
from rate.tails import clip, trained


def isolate(g):
    baseline = next(float(r["risk_brier"]) for r in read(g, "scores") if r["name"] == "none")
    starts = []
    rows = []
    slopes = []
    for m in periods(g):
        src, path = paths(g, m)
        z = load(path / "evaluation.npz")
        p = z["p"][:, 0].astype("f").astype(float)
        s = z["side"][:, 0]
        y = z["y"][:, 0]
        beta = protocol(load(src / "quantizers.npz"), "C")[1][0]["coef"]
        extra = trained(src)

        def fit(b, p, s=s):
            return expit(b[s] + b[-1] * odds(p))

        C = fit(beta, p)
        starts.append(np.column_stack([p, y, C]))
        estimates = []
        for w in (4, 8):
            b = extra[f"C{w}clip.0"]
            pc = clip(p, w)
            estimates.extend([fit(beta, pc), fit(b, p), fit(b, pc)])
            slopes.append(
                {"group": g, "month": m, "width": w, "before": beta[-1], "after": b[-1]}
            )
        rows.append(np.column_stack(estimates))
    p, y, C = np.concatenate(starts).T
    f = np.concatenate(rows)
    segments = []
    for i, w in enumerate((4, 8)):
        a = compact_coordinate(w)[0]
        masks = {
            "all": np.ones(len(y), bool),
            "low": p < a,
            "high": p > 1 - a,
            "inside": (p >= a) & (p <= 1 - a),
        }
        for j, kind in enumerate(("forecast_only", "calibration_only", "both")):
            q = f[:, i * 3 + j]
            for sub, k in masks.items():
                diff = (C[k] - y[k]) ** 2 - (q[k] - y[k]) ** 2
                segments.append(
                    {
                        "group": g,
                        "width": w,
                        "stage": kind,
                        "region": sub,
                        "rows": int(k.sum()),
                        "threshold": a,
                        "n_events": int(y[k].sum()),
                        "observed": float(y[k].mean()) if k.any() else "",
                        "C_avg": float(C[k].mean()) if k.any() else "",
                        "alternative_avg": float(q[k].mean()) if k.any() else "",
                        "risk_pp_contribution": 100 * diff.sum() / (len(y) * baseline),
                    }
                )
    return segments, slopes


if __name__ == "__main__":
    with threadpool_limits(1):
        data = [isolate(g) for g in GROUPS]
        write(ROOT / "clipping.csv", [x for items, _ in data for x in items])
        write(ROOT / "slopes.csv", [x for _, items in data for x in items])
