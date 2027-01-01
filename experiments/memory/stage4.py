"""Focus on non-self borrowing after a strong, same-market feedback baseline."""

import numpy as np
from scipy.special import softmax

from keys import memory, normalize
from local import local, update
from stage2 import OUT, extra, panel, report
from tape import PERIODS, book


def local_control(d, q):
    a = update(d["t"], q, d["y"], memory(d, "shape.bag"))
    return local(q, a, "own")


def soft_centers(d):
    old = book(PERIODS[0]).d
    centers = {k: [] for k in ("zsoft", "xsoft")}
    months = d["t"].astype("datetime64[s]").astype("datetime64[M]")
    for m in np.unique(months):
        region = months == m
        code = book(str(m)).d
        z = (d["z"][region] / code["factor"] + code["center"] - old["center"]) * old["factor"]
        x = (d["x"][region] * code["xsd"] + code["xmean"] - old["xmean"]) / old["xsd"]
        for family, tag, state in [("book", "zsoft", z), ("shape", "xsoft", x)]:
            ctr = old[family]
            square = np.sum(ctr**2, axis=-1)
            distance = square[:, None] + square[None, :] - 2 * ctr @ ctr.T
            tau = np.median(np.sort(distance, axis=1)[:, 1])
            gain = 2 * state @ ctr.T - square
            centers[tag].append(normalize(softmax(2 * gain / tau, axis=-1), 0.01).astype("f"))
    return {k: np.concatenate(v) for k, v in centers.items()}


def address(d, name):
    if name == "manual":
        h = d["history"]
        short = ((np.exp(h[..., 0]) - 0.1) / (np.exp(h[..., 2]) - 0.1).clip(1.0e-4)) ** 2 / 12.0
        ratio = h[..., 2] - h[..., 3]
        a = np.searchsorted([-0.9, -0.55, -0.30, -0.12, 0.04, 0.20, 0.45], ratio)
        b = np.searchsorted([0.02, 0.07, 0.15], short)
        return np.eye(32, dtype="f")[a * 4 + b]
    if name in ("zsoft", "xsoft"):
        return soft_centers(d)[name]
    if name == "i":
        return memory(d, name)
    return extra(d, name)


CONTROLS = (
    "w",
    "shape",
    "r",
    "risk",
    "vol",
    "i",
    "pace",
    "dir",
    "prob",
    "manual",
    "zsoft",
    "xsoft",
    "trade",
    "prior",
    "x",
    "z",
    "w.bag",
)


def run():
    d = panel()
    with np.load(OUT / "second.npz") as v:
        q = v["quick"]
    local_q = local_control(d, q)
    out = {"quick": q, "local": local_q}
    for k in CONTROLS:
        x = address(d, k)
        if x.shape[-1] > 32:
            x = x.astype("f")
        s = update(d["t"], local_q, d["y"], x)
        out[k] = local(local_q, s, "other")
    report(d, out, "local")
    np.savez(OUT / "fourth.npz", **out)


if __name__ == "__main__":
    run()
