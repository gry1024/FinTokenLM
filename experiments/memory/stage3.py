"""Separating same-asset and other-asset residual borrowing. Development only."""

import numpy as np

from local import local, update
from stage2 import OUT, extra, normalize, panel, report

NAMES = (
    "bias",
    "prob",
    "w",
    "w.bag",
    "shape.bag",
    "pace.bag",
    "i.bag",
    "avgz",
    "avgx",
    "prior",
    "trade",
    "z",
)


def run():
    d = panel()
    t, y = d["t"], d["y"]
    with np.load(OUT / "second.npz") as z:
        q = z["quick"]
    result = {}
    for name in NAMES:
        x = normalize(d["avgx"], 4.0) if name == "avgx" else extra(d, name)
        result[name] = update(t, q, y, x)
    np.savez(OUT / "third.npz", **result)
    for scenario in ("own", "other", "combined"):
        pred = {name: local(q, st, scenario) for name, st in result.items()}
        print("mode", scenario)
        report(d, dict(quick=q, **pred), "quick")


if __name__ == "__main__":
    run()
