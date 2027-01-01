"""Compare the locked quarter-weight forecasts with contemporaneous controls.

Runs from the included compressed rows and needs no PyTorch, quotes or weights.
"""

from __future__ import annotations
from pathlib import Path
import sys
import argparse
import csv

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from study.stats import paired, holm, decisive, write
from proof.read import load, export

HERE = Path(__file__).resolve().parent
MAIN = ("raw", "base", "repeat", "shape")
REFERENCES = (*MAIN, "soft", "candle", "ratio", "vol", "risk", "raw_word")
OUT = HERE / "results"


def evaluate(group, args):
    m, z = load(group)
    if args.csv:
        export(args.csv, m, z, args.asset, args.sample)
    p = {k[3:]: a.astype(float) for k, a in z.items() if k.startswith("p__")}
    y = z["y"].astype(float)
    target = (y > 1.0).astype(float)
    t, r = np.unique(z["t"], return_inverse=True)
    c = z["asset"]
    months = t.astype("datetime64[s]").astype("datetime64[M]").astype(str)

    def arrange(row):
        a = np.full((len(t), len(m["assets"])), np.nan)
        a[r, c] = row
        return a

    def mixture(name):
        return 0.75 * p["raw"] + 0.25 * p[name]

    def contrast(a, b):
        x = arrange(a)
        y = arrange(b)
        stat = paired(x, y, t)
        stat["monthly"] = []
        for i in m["months"]:
            mask = months == i
            stat["monthly"].append(float(100 * np.nansum(y[mask] - x[mask]) / np.nansum(y[mask])))
        return stat

    def brier(a, b):
        v = contrast((a - target) ** 2, (b - target) ** 2)
        v["actions"] = decisive(a, b, y, 10.0, 0.5)
        return v

    candidate = mixture("word")
    result = {name: brier(candidate, mixture(name)) for name in REFERENCES}
    result["half"] = brier(candidate, 0.5 * p["raw"] + 0.5 * p["word"])
    extras = {
        f"{a}/{b}": brier(p[a], p[b])
        for a, b in [
            ("word", "base"),
            ("word", "ratio"),
            ("word", "shape"),
            ("word", "candle"),
            ("word", "soft"),
            ("word", "raw"),
            ("raw_word", "raw"),
        ]
    }
    extras["next"] = contrast(z["ipd__word"], z["ipd__base"])
    doc = dict(
        **m, n_used=int(len(np.unique(c))), events=int(target.sum()), mixtures=result, separate=extras
    )
    write(OUT / (group + ".json"), doc)
    for k, v in {**result, **extras}.items():
        print(
            group,
            k,
            round(v["percent"], 4),
            np.round(v["blocks"]["168"]["percent"], 4),
            np.round(v["blocks"]["168"]["p"], 4),
            v["wins"],
            v["assets"],
            flush=True,
        )
    return doc


def report(group_results):
    paired_panels = set(group_results) == {"transfer", "prior"}
    output = {}
    for name in MAIN:
        sides = {g: d["mixtures"][name] for g, d in group_results.items()}
        output[name] = dict(
            p_max=max(v["blocks"]["168"]["p"] for v in sides.values()),
            groups={
                g: dict(gain=x["percent"], ci=x["blocks"]["168"]["percent"], p=x["blocks"]["168"]["p"])
                for g, x in sides.items()
            },
        )
    for name, a in zip(MAIN, holm([v["p_max"] for v in output.values()])):
        item = output[name]
        item["holm"] = a
        item["passed_both"] = bool(
            paired_panels and a < 0.05 and min(q["ci"][0] for q in item["groups"].values()) > 0
        )
    write(OUT / "quarter.json", dict(both_panels=paired_panels, comparisons=output))
    with (OUT / "quarter.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["group", "task", "other", "loss", "reference", "pct", "low", "high", "p", "wins", "assets"]
        )
        for g, d in group_results.items():
            for task in ("mixtures", "separate"):
                for k, v in d[task].items():
                    q = v["blocks"]["168"]
                    w.writerow(
                        [
                            g,
                            task,
                            k,
                            v["model"],
                            v["reference"],
                            v["percent"],
                            *q["percent"],
                            q["p"],
                            v["wins"],
                            v["assets"],
                        ]
                    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="*")
    ap.add_argument("--csv")
    ap.add_argument("--asset")
    ap.add_argument("--sample", type=int)
    a = ap.parse_args()
    groups = a.groups or [
        g for g in ("transfer", "prior") if (HERE.parent / "data/proof/data" / (g + ".js")).exists()
    ]
    if a.csv and len(groups) != 1:
        ap.error("export one group at a time")
    reports = {g: evaluate(g, a) for g in groups}
    if not a.csv:
        report(reports)
