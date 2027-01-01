"""Compare memory keys after adding rapid common feedback."""

import numpy as np

from explore import OUT, adjust, baseline, memory, panel, replay, report
from keys import compact, normalize

CODES = (
    "w",
    "shape",
    "r",
    "risk",
    "vol",
    "pace",
    "dir",
    "prob",
    "w.bag",
    "pace.bag",
    "shape.bag",
    "i.bag",
    "r.bag",
    "risk.bag",
    "vol.bag",
    "avgz",
    "z",
    "x",
    "prior",
    "scalar",
)


def extra(d, name):
    if name in CODES:
        return memory(d, name)
    if name == "bias":
        return np.ones(d["y"].shape + (1,), dtype="f")
    if name == "paceOnly":
        return normalize(compact(d)[..., 5:], 1.0)
    if name == "volOnly":
        return normalize(compact(d)[..., :5], 1.0)
    if name == "price":
        x = d["x"]
        return normalize(
            x[
                ...,
                np.array([16 * k + j for k in range(4) for j in (3, 4, 5, 6, 7, 12, 13, 14, 15)]),
            ],
            3.0,
        )
    if name == "trade":
        x = d["x"]
        return normalize(
            x[..., np.array([16 * k + j for k in range(4) for j in (0, 1, 2, 8, 9, 10, 11)])],
            2.65,
        )
    if name == "pInteraction":
        q = memory(d, "w.bag")
        p = d["p"][..., None]
        return normalize(np.concatenate([q * (1.0 - p), q * p], axis=-1), 0.5)
    raise KeyError(name)


def run():
    d = panel()
    t, p, y = d["t"], d["p"], d["y"]
    _, daily, _ = replay(t, p, y)
    q = baseline(t, daily, y, half=72)
    out = {"daily": daily, "quick": q}
    for name in CODES + ("bias", "paceOnly", "volOnly", "price", "trade", "pInteraction"):
        out[name] = adjust(t, q, y, extra(d, name))
    report(d, out, "quick")
    np.savez(OUT / "second.npz", **out)


if __name__ == "__main__":
    run()
