"""Recompute the cost of replacing T in the fixed 75/25 combination from packaged rows."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
import numpy as np
from proof.read import Calendar, holm, load

GROUPS = ("transfer", "prior")
CHEAP = ("HAR", "LR", "LRW")
PAIRS = [
    ("M", "X"), ("M", "X_BASE"), ("T", "X"), ("T", "BASE"),
    ("LRW", "LR"), ("X_LRW", "X_LR"),
    *[(a, b) for k in CHEAP for a, b in (("M", "X_" + k), ("X_" + k, "X"), ("T", k))],
]


def panel(group):
    meta, z = load(group)
    with np.load(HERE / (group + ".npz")) as v:
        assert v["assets"].tolist() == meta["assets"] and v["months"].tolist() == meta["months"]
        assert all(np.array_equal(v[k], z[k]) for k in ("t", "asset"))
        assert np.array_equal(v["event"], z["y"] > 1)
        p = dict(X=z["p__raw"].astype(float), T=z["p__word"].astype(float),
                 BASE=z["p__base"].astype(float), HAR=v["har"], LR=v["logit"], LRW=v["last"])
    for k in ("T", "BASE", *CHEAP):
        p["M" if k == "T" else "X_" + k] = .75 * p["X"] + .25 * p[k]
    return meta, z, p


def calibrated(meta, z, p):
    from calibration.online import replay

    t, ix = np.unique(z["t"].astype("i8"), return_inverse=True)
    j = z["asset"]
    target = np.full((len(t), len(meta["assets"])), np.nan)
    target[ix, j] = z["y"] > 1
    buf = np.full_like(target, np.nan)
    result = {}
    for name, prob in p.items():
        buf[ix, j] = prob
        _, local, log = replay(t, buf, target)
        assert np.all(log[:, 1] <= log[:, 0])
        result[name] = local[ix, j]
    return result


def compare(clock, y, a, b):
    v = clock.paired((a - y) ** 2, (b - y) ** 2)
    w = v["blocks"]["168"]
    hit = a >= .2
    ref = b >= .2
    added, lost = hit & ~ref, ~hit & ref
    delta = hit.astype(int) - ref
    net = delta * (5 * y - 1)
    diff = np.bincount(clock.row, weights=net)
    vals = 1000 * clock.resample(diff) / clock.resample(np.bincount(clock.row))
    left, right = np.quantile(vals, [.025, .975])
    return dict(brier=v["model"], reference_brier=v["reference"], reduction=v["percent"],
                lo=w["percent"][0], hi=w["percent"][1], p=w["p"], wins=v["wins"], assets=v["assets"],
                month_wins=sum(u > 0 for u in v["monthly"] if u is not None),
                checks=int(delta.sum()), new_hits=int((added & y).sum()), lost_hits=int((lost & y).sum()),
                new_false=int((added & ~y).sum()), lost_false=int((lost & ~y).sum()),
                net=int(net.sum()), per1000=1000 * net.mean(), net_lo=left, net_hi=right)


def run(group, raw_only=False, export=None, asset=None):
    meta, z, p = panel(group)
    y = z["y"] > 1
    calendar = Calendar(meta, z, 168)
    views = {"raw": p}
    print(group, len(y), "settled", int(y.sum()), "high", flush=True)
    if not raw_only:
        views["online"] = calibrated(meta, z, p)
    if export:
        sel = np.flatnonzero(z["asset"] == meta["assets"].index(asset)) if asset else range(len(y))
        cols = {stage + "_" + name: v for stage, cols in views.items() for name, v in cols.items()}
        with export.open("w", newline="", encoding="utf8") as f:
            out = csv.writer(f)
            out.writerow(["market", "utc", "ratio", "event", *cols])
            for i in sel:
                out.writerow([meta["assets"][z["asset"][i]], str(np.datetime64(int(z["t"][i]), "s")),
                              float(z["y"][i]), int(y[i]), *(v[i] for v in cols.values())])
        return
    costs, comparisons = [], []
    for stage, methods in views.items():
        for k, prob in methods.items():
            brier = ((prob - y) ** 2).mean()
            alert = prob >= .2
            summary = dict(group=group, stage=stage, model=k, n=len(y), events=int(y.sum()),
                           brier=brier, predicted=prob.sum(), checks=int(alert.sum()),
                           hits=int((alert & y).sum()), false=int((alert & ~y).sum()))
            if stage == "raw" and k in ("T", "BASE", *CHEAP):
                shift = prob - p["X"]
                # Both terms in Brier units, positive correction less the size penalty.
                summary.update(alignment=.5 * np.mean((y - p["X"]) * shift),
                               penalty=.0625 * np.mean(shift ** 2))
            costs.append(summary)
        for a, b in PAIRS:
            q = compare(calendar, y, methods[a], methods[b])
            comparisons.append(dict(group=group, stage=stage, candidate=a, reference=b, **q))
            if a == "M" or (a, b) == ("T", "HAR"):
                print(f'{stage:6} {a}/{b:7} {q["reduction"]:+.3f}% [{q["lo"]:+.3f}, {q["hi"]:+.3f}] '
                      f'net {q["net"]:+d} ({q["per1000"]:+.3f} per 1000)', flush=True)
    return costs, comparisons


def correction(items):
    raw = [r for r in items if r["stage"] == "raw" and r["candidate"] == "M"]
    summary = {}
    for k in CHEAP:
        rows = [v for v in raw if v["reference"] == "X_" + k]
        summary[k] = dict(p_max=max(v["p"] for v in rows), low=min(v["lo"] for v in rows))
    for q, adjusted in zip(summary.values(), holm([r["p_max"] for r in summary.values()])):
        q.update(holm=adjusted, passed=bool(adjusted < .05 and q["low"] > 0))
    return summary


def dump(name, rows):
    with (HERE / name).open("w", encoding="utf8", newline="") as f:
        headers = dict.fromkeys(k for row in rows for k in row)
        writer = csv.DictWriter(f, fieldnames=list(headers))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", nargs="?", choices=GROUPS)
    p.add_argument("--raw-only", action="store_true", help="NumPy only, skip calibration")
    p.add_argument("--emit", action="store_true", help="recreate the two full comparison tables")
    p.add_argument("--export", type=Path)
    p.add_argument("--asset")
    args = p.parse_args()
    if args.emit and (args.group or args.raw_only):
        p.error("--emit requires both complete groups")
    if args.export and not args.group:
        p.error("choose a group for --export")
    costs, differences = [], []
    for g in ([args.group] if args.group else GROUPS):
        out = run(g, args.raw_only, args.export, args.asset)
        if not out:
            return
        costs.extend(out[0])
        differences.extend(out[1])
    if not args.group:
        test = correction(differences)
        print("two periods", test)
    if args.emit:
        dump("scores.csv", costs)
        dump("contrasts.csv", differences)
        (HERE / "tests.json").write_text(json.dumps(test, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
