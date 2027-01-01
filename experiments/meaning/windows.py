"""Rescore published five-bit readers at the three horizons on the historical rows.
All test labels are checked against endpoints and exact counts. No fitting on new assets.
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[1]) / _sub)) if (Path(HERE.parents[1]) / _sub).is_dir() else None
from meaning.read import losses, DATA, GROUPS
from meaning.portable import table, quantize
from meaning.ties.score import apply
from meaning.challenge.score import replace
from meaning.revision.read import evaluation, publish
from proof.read import load

CONTROL = HERE / "challenge"
PAIRS = ("W/S", "W/C", "W/H", "W/mean", "W/ratio", "W/count")


def panel(g):
    release = g == "blind"
    file = ("december" if release else g) + ".npz"
    meta, z = load(g)
    t = z["t"]
    months = t.astype("datetime64[s]").astype("datetime64[M]")
    with np.load(DATA / file) as f:
        assert all(np.array_equal(z[k], f[k]) for k in ("t", "asset"))
        ids = f["codes"]
        y = apply(g, t, z["asset"], np.unpackbits(f["labels"], axis=1, count=66), "also_double")
    with np.load(CONTROL / file) as f:
        hand = {k: f[k] for k in ("C", "H")}
    with np.load(CONTROL / ("december.npz" if release else "readers.npz")) as f:
        fit = dict(f)
    cols = {"W": 3, "S": 4} if release else {"W": 3, "S": 4, "ratio": 5, "count": 6}
    fields = {**{k: ids[:, i] for k, i in cols.items()}, **hand}
    parts = {k: np.empty((len(y), 3, 5), dtype="f") for k in [*fields, "mean"]}
    event = {k: np.zeros(66) for k in parts}
    for m in meta["months"]:
        mask = np.ones(len(y), bool) if release else months == np.datetime64(m)
        name = "fit-december" if release else m
        with np.load(DATA / (name + ".npz")) as f:
            d = dict(f)
        tabs = {k: table(d, j) for k, j in cols.items()}
        tabs.update({k: table(replace(d, fit, name, k), 3) for k in hand})
        if release:
            for k, v in tabs.items():
                f = (HERE if k == "W" else HERE / "wire") / (k + ".u16")
                assert f.read_bytes() == v.tobytes()
        p0 = quantize(d["cross"][0] / d["gram"][0, 0])
        for k in parts:
            pred = (p0 if k == "mean" else tabs[k][fields[k][mask]]).astype(float) / 10000
            parts[k][mask] = losses(pred, y[mask])
            event[k] += np.sum((pred - y[mask]) ** 2, axis=0)
    out = evaluation(meta, z, parts, event, [k for k in PAIRS if k.split("/")[1] in parts], y)
    out["fields"] = d["labels"].tolist()
    if release:
        # Hold-out frequencies are published only to the lab; these never enter pocket.html.
        out["observed"] = [
            dict(n=int((ids[:, 3] == k).sum()), yes=y[ids[:, 3] == k].sum(0).tolist()) for k in range(32)
        ]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    panels = {g: panel(g) for g in ("blind", *GROUPS)}
    if a.save:
        publish(HERE / "windows", dict(panels=panels))
