"""Decompose the W-C gap by duration and delay, using only NumPy."""

from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from proof.read import Calendar, holm
from meaning.revision.read import DATA, solve
from meaning.wire.read import WEIGHTS

WINDOWS = tuple((g, h) for g in (0, 5) for h in (5, 15, 30, 60)) + ((15, 5), (30, 5), (60, 5))
CHOSEN = ("W", "C", "S", "V", "D", "H")
INHERITED = [WINDOWS.index(t) for t in ((0, 5), (0, 15), (5, 60))]

from proof.read import test

KEYS = [f"{g}+{h}" for g, h in WINDOWS]
GROUPS = ("late", "first")
CONTRASTS = ("longer", "delay5", "delay60", "interaction")


def calculate(g):
    with np.load(DATA / (g + ".npz")) as f:
        ids = {k: f["codes"][:, f["arms"].tolist().index(k)] for k in CHOSEN}
        times = f["t"].astype("i8")
        asset = f["asset"]
        assets = f["assets"].tolist()
        anchor = np.unpackbits(f["labels"], axis=1, count=66)
    with np.load(HERE / (g + ".npz")) as f:
        y = np.unpackbits(f["labels"], axis=1, count=22 * len(KEYS)).reshape(-1, len(KEYS), 22)
    assert np.array_equal(y[:, INHERITED].reshape(len(times), 66), anchor)
    meta = dict(assets=assets, hours=len(np.unique(times)), n=len(times))
    clock = Calendar(meta, dict(t=times, asset=asset, previous=np.full(len(times), np.nan)), 168)
    month = times.astype("datetime64[s]").astype("datetime64[M]")
    loss = {k: np.zeros((len(y), len(KEYS))) for k in CHOSEN}
    exact = {k: np.zeros((3, len(KEYS))) for k in CHOSEN}
    parts = {k: np.zeros((len(KEYS), 22)) for k in CHOSEN}
    for m in np.unique(month):
        take = month == m
        with np.load(HERE / "fit" / (str(m) + ".npz")) as f:
            n, cross = f["n"], f["cross"]
        sample = y[take].astype(float)
        avg = sample.mean(0)
        for j, k in enumerate(CHOSEN):
            p = solve(n[j], cross[j].reshape(32, -1)).reshape(32, -1, 22)
            z = ids[k][take]
            err = (p[z] - sample) ** 2
            loss[k][take] = err @ WEIGHTS
            parts[k] += err.sum(0)
            # Murphy identity within each month. Bins are the fixed word identities;
            # empirical rates are diagnostic and are never returned as forecasts.
            hot = np.eye(32)[z]
            count = hot.sum(0)[:, None, None]
            rate = (hot.T @ sample.reshape(len(z), -1)).reshape(32, -1, 22) / np.maximum(1, count)
            exact[k][0] += len(z) * (avg * (1 - avg)) @ WEIGHTS
            exact[k][1] += (count * (rate - avg) ** 2).sum(0) @ WEIGHTS
            exact[k][2] += (count * (rate - p) ** 2).sum(0) @ WEIGHTS
    for k, (uncertainty, resolution, reliability) in exact.items():
        assert np.allclose(uncertainty - resolution + reliability, loss[k].sum(0))
    stats = {}
    for i, tag in enumerate(KEYS):
        a, b = loss["W"][:, i], loss["C"][:, i]
        comp = clock.paired(a, b)
        precise = comp.pop("blocks")["168"]
        avg = {k: float(v[:, i].mean()) for k, v in loss.items()}
        by_family = {}
        for k in ("W", "V", "C"):
            by_family[k] = [float(r.mean() / len(y)) for r in np.split(parts[k][i], [8, 13, 16, 19])]
        stats[tag] = dict(
            **comp,
            ci=precise["percent"],
            means=avg,
            family=by_family,
            p=precise["p"],
            absolute_ci=precise["absolute"],
            resolution=float((exact["W"][1, i] - exact["C"][1, i]) / len(y)),
            calibration=float((exact["C"][2, i] - exact["W"][2, i]) / len(y)),
        )
    advantage = loss["C"] - loss["W"]
    gain = lambda d, h: advantage[:, WINDOWS.index((d, h))]
    longer = gain(0, 60) - gain(0, 5)
    delay5 = gain(5, 5) - gain(0, 5)
    delay60 = gain(5, 60) - gain(0, 60)
    counts = clock.resample(clock.total(np.ones(len(y))).sum(1))
    effects = {}
    for k, delta in zip(CONTRASTS, (longer, delay5, delay60, delay5 - delay60)):
        avg = float(delta.mean())
        resampled = clock.resample(clock.total(delta).sum(1))
        ci, p = test(resampled[counts > 0] / counts[counts > 0], avg)
        effects[k] = dict(mean=avg, ci=ci, p=p)
    return dict(n=len(times), windows=stats, tests=effects)


def write(doc):
    (HERE / "result.json").write_text(json.dumps(doc, allow_nan=False, indent=1) + "\n")
    with (HERE / "windows.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "group",
                "wait",
                "width",
                *CHOSEN,
                "C-W",
                "gain_pct",
                "lo",
                "hi",
                "resolution_W-C",
                "calibration_C-W",
            ]
        )
        for g, v in doc["groups"].items():
            for (a, b), r in zip(WINDOWS, v["windows"].values()):
                w.writerow(
                    [
                        g,
                        a,
                        b,
                        *[r["means"][k] for k in CHOSEN],
                        r["absolute"],
                        r["percent"],
                        *r["ci"],
                        r["resolution"],
                        r["calibration"],
                    ]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    groups = {g: calculate(g) for g in GROUPS}
    adj = holm([max(v["tests"][k]["p"] for v in groups.values()) for k in CONTRASTS])
    joint = {}
    for k, r in zip(CONTRASTS, adj):
        bounds = [v["tests"][k]["ci"] for v in groups.values()]
        joint[k] = dict(
            holm=r,
            positive=r < 0.05 and all(v[0] > 0 for v in bounds),
            negative=r < 0.05 and all(v[1] < 0 for v in bounds),
        )
    print(joint)
    for key in KEYS:
        print(key, *(round(v["windows"][key]["percent"], 4) for v in groups.values()))
    if args.save:
        write(dict(groups=groups, joint=joint))
