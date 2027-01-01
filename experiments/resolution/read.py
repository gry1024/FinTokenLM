"""Reproduce the minute versus 15-second source effects, starting at saved forecasts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from proof.read import load, Calendar, holm, export

OUT = Path(__file__).resolve().parent / "results"
GROUPS = ("cohort", "early", "transfer", "prior")
NEW = ("minute19", "minute_word", "minute_shape")
TEST = (
    "minute19/candle",
    "minute_word/minute19",
    "word/minute_word",
    "minute_word/minute_shape",
    "word/shape",
)
OTHER = ("word/minute19", "word/candle", "shape/minute_shape", "minute_word/base", "raw/candle")
METRIC = "168"


def bundle(group, meta, rows):
    from engine.market import CACHE, save

    data = {}
    for month in meta["months"]:
        path = CACHE / group / "forecasts" / month / "minute.npz"
        with np.load(path) as f:
            assert f["assets"].tolist() == meta["assets"]
            ix, asset = np.nonzero(np.isfinite(f["y"]))
            d = dict(t=f["t"][ix].astype("u4"), asset=asset.astype("u1"), y=f["y"][ix, asset])
            d.update({"p__" + k: f["p__" + k][ix, asset].astype("f") for k in NEW})
            for k, v in d.items():
                data.setdefault(k, []).append(v)
    d = {k: np.concatenate(v) for k, v in data.items()}
    assert all(np.array_equal(d[k], rows[k]) for k in ("t", "asset"))
    assert np.allclose(d.pop("y"), rows["y"], atol=1e-5)
    save(OUT / (group + ".npz"), **d)


def replay(group, args):
    meta, z = load(group)
    if args.pack:
        bundle(group, meta, z)
    with np.load(OUT / (group + ".npz")) as f:
        for k in ("t", "asset"):
            assert np.array_equal(z[k], f[k])
        for name in NEW:
            z["p__" + name] = f["p__" + name]
    x = Calendar(meta, z, 168)
    target = z["y"] > 1
    keys = (*NEW, "word", "candle", "shape", "raw", "base")
    probabilities = {k: z["p__" + k].astype(float) for k in keys}
    if args.csv:
        columns = {k: z[k] for k in ("t", "asset", "previous", "y", *["p__" + k for k in keys])}
        export(args.csv, meta, columns, args.asset, args.sample)
    loss = {k: (v - target) ** 2 for k, v in probabilities.items()}
    result = dict(
        meta, events=int(target.sum()), means={k: float(a.mean()) for k, a in loss.items()}, pairs={}
    )
    print(group, meta["n"], result["events"], "events", flush=True)
    for pair in (*TEST, *OTHER):
        first, second = pair.split("/")
        a, b = loss[first], loss[second]
        v = x.paired(a, b)
        delta = np.bincount(z["asset"], weights=b - a, minlength=len(meta["assets"]))
        total = np.bincount(z["asset"], weights=b, minlength=len(meta["assets"]))
        v["by_asset"] = [float(100 * c / t) if t > 0 else None for c, t in zip(delta, total)]
        v["months_won"] = sum(m > 0 for m in v["monthly"])
        result["pairs"]["brier:" + pair] = v
        lo, hi = v["blocks"][METRIC]["percent"]
        print(
            f" {pair:26s} {1e5 * v['absolute']:+7.2f} per 100k   {v['percent']:+.3f}% [{lo:+.3f},{hi:+.3f}]  {v['wins']}/{v['assets']} markets"
        )
    assert (
        abs(
            sum(result["pairs"]["brier:" + k]["absolute"] for k in TEST[:3])
            - result["pairs"]["brier:word/candle"]["absolute"]
        )
        < 1e-12
    )
    # Difference of two absolute gains under the same IPD prefix.
    contrast = (loss["shape"] - loss["word"]) - (loss["minute_shape"] - loss["minute_word"])
    v = x.paired(np.zeros_like(contrast), contrast)
    result["interaction"] = {"absolute": v["absolute"], "ci": v["blocks"][METRIC]["absolute"]}
    return result


def main(a):
    groups = a.groups or GROUPS
    results = {g: replay(g, a) for g in groups}
    if set(groups) == set(GROUPS):
        p = [
            max(d["pairs"]["brier:" + pair]["blocks"][METRIC]["p"] for d in results.values())
            for pair in TEST
        ]
        joint = {}
        for pair, raw, q in zip(TEST, p, holm(p)):
            key = "brier:" + pair
            ok = (
                all(d["pairs"][key]["blocks"][METRIC]["percent"][0] > 0 for d in results.values())
                and q < 0.05
            )
            joint[key] = dict(max_p=raw, holm=q, positive_all=ok)
            for d in results.values():
                d["pairs"][key]["holm"] = q
        print("Across all four samples", joint)
        if a.save:
            (OUT / "decomposition.json").write_text(
                json.dumps(dict(joint=joint, groups=results), indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="*")
    p.add_argument("--pack", action="store_true", help="requires monthly forecast cache")
    p.add_argument("--save", action="store_true")
    p.add_argument("--csv")
    p.add_argument("--sample", type=int)
    p.add_argument("--asset")
    a = p.parse_args()
    if a.csv and len(a.groups) != 1:
        p.error("export one group at a time")
    main(a)
