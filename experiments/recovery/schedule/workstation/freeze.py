"""Fit the existing duration calibrator once, through the end of the client year."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[4]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import iso, utc
from recovery.schedule.calibrate import dataset, fit, IDENTITY, J
from studio.watch import COEFFICIENTS, MODELS, design


def freeze():
    z, curves = dataset("client")
    use = (z["t"] >= utc("2025-08-01")) & (z["t"] + 3900 <= utc("2026-08-01"))
    lower = z["lower"][use]
    free = J > lower[:, None]
    y = (J <= z["d"][use, None])[free]
    coeffs = {}
    for key in MODELS:
        x = np.ascontiguousarray(design(lower, curves[key][use])[free])
        coeffs[key] = fit(x, x.T @ y, IDENTITY.copy()).tolist()
    return dict(
        source="client", cutoff_utc="2026-08-01 00:00", applicable_from_utc="2026-12-01 00:00",
        alarms=int(use.sum()), free_points=len(y), latest_maturity_utc=iso(z["t"][use].max() + 3900),
        order=["a", "b", "c", "e"], coefficients=coeffs,
    )


if __name__ == "__main__":
    result = freeze()
    COEFFICIENTS.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(COEFFICIENTS, result["alarms"], "alarms through", result["latest_maturity_utc"], "UTC")
