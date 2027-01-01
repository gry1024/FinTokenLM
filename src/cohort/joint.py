"""Join the frozen comparison families across the two replication panels.

Uses only scores already calculated on calendar-aligned market hours.
No models, thresholds or inclusion rules are chosen by a test-set loss.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import CACHE, ROOT
from cohort.panel import store
from study.stats import holm, write, paired
from cohort.results import Experiment
from studio.archive import emit

DIR = ROOT / "data/results" / "panels"
GROUPS = ("client", "cohort", "early", "blind")
MAIN = ("cohort", "early")
TESTS = {
    "same_input": [
        ("A", "v1", "brier:word/base"),
        ("B", "v1", "brier:raw_word/raw"),
        ("C", "equal", "brier:M+D/M"),
        ("D", "equal", "brier:F+O/F"),
    ],
    "quantized": [
        ("Cq", "equal", "brier:M+D/M+d"),
        ("Dq", "equal", "brier:F+O/F+o"),
    ],
}
TASKS = (
    "v1",
    "same",
    "equal",
    "future",
    "ar",
    "context",
    "hierarchy",
    "order",
    "brief",
    "slope",
    "dispatch",
    "projection",
)


def source(g, task):
    file = "projection.json" if task == "projection" else "summary-" + task + ".json"
    return json.loads((store(g) / file).read_text())


def family(data, tests):
    rows = []
    for label, task, pair in tests:
        panels = {g: data[g][task]["pairs"][pair] for g in MAIN}
        q = {g: v["blocks"]["168"] for g, v in panels.items()}
        p = max(a["p"] for a in q.values())
        rows.append(
            dict(
                id=label,
                task=task,
                contrast=pair,
                worst_p=p,
                groups={
                    g: dict(
                        n=v["n"],
                        brier=v["model"],
                        ref=v["reference"],
                        gain=v["percent"],
                        ci=q[g]["percent"],
                        p=q[g]["p"],
                        wins=v["wins"],
                        assets=v["assets"],
                        months=sum(x > 0 for x in v["monthly"]),
                    )
                    for g, v in panels.items()
                },
            )
        )
    for row, adjusted in zip(rows, holm([r["worst_p"] for r in rows])):
        row["holm"] = float(adjusted)
        lo = min(x["ci"][0] for x in row["groups"].values())
        hi = max(x["ci"][1] for x in row["groups"].values())
        row["supported"] = bool(lo > 0 and adjusted < 0.05)
        row["reversed"] = bool(hi < 0 and adjusted < 0.05)
    return rows


def pieces(group):
    """Action changes for the 20% rule. Cost units, not cash or trade returns."""
    exp = Experiment(group)
    v = exp.read("v1")
    y, t, dates = exp.target, exp.t, exp.month
    observed = np.isfinite(y)
    yes = y == 1
    models = {}
    for k in ("word", "raw", "raw_word", "base", "candle", "soft", "shape"):
        p = v["p__" + k].astype(float)
        alert = p >= 0.20
        models[k] = dict(
            checks=int(alert.sum()),
            hits=int((alert & yes).sum()),
            fp=int((alert & ~yes).sum()),
            misses=int((~alert & yes).sum()),
            cost=float(np.nansum(alert + 10 * y * (1 - 0.5 * alert))),
        )
    pairs = {}
    for name, ref in [("word", k) for k in ("base", "raw", "soft", "shape", "candle")] + [
        ("raw_word", "raw")
    ]:
        a, b = [v["p__" + k].astype(float) >= 0.2 for k in (name, ref)]
        new = a & ~b
        lost = b & ~a
        delta = a.astype(float) - b
        change = np.where(observed, -delta + 5 * delta * y, np.nan)
        case = dict(
            add_hits=int((new & yes).sum()),
            lose_hits=int((lost & yes).sum()),
            add_false=int((new & ~yes).sum()),
            save_false=int((lost & ~yes).sum()),
            extra=int(np.sum(delta)),
            benefit=int(np.nansum(change)),
        )
        scale = 1000
        benefit = paired(np.where(observed, 0.0, np.nan), change, t, blocks=(168,))
        case.update(
            per1000=benefit["absolute"] * scale, per1000_ci=scale * benefit["blocks"]["168"]["absolute"]
        )
        pairs[name + "/" + ref] = case
    return dict(rule=0.2, miss=10, fraction=0.5, models=models, pairs=pairs)


def short(v):
    item = {
        k: j
        for k, j in v.items()
        if k in ("group", "assets", "months", "hours", "n", "events", "high", "interaction", "means")
    }
    item["losses"] = {
        k: {x: y for x, y in a.items() if x != "calibration"} for k, a in v.get("losses", {}).items()
    }
    item["pairs"] = {}
    for key, x in v.get("pairs", {}).items():
        if "blocks" not in x:
            continue
        a = {
            k: x[k]
            for k in (
                "n",
                "model",
                "reference",
                "absolute",
                "percent",
                "wins",
                "assets",
                "loo",
                "monthly",
                "by_asset",
                "holm",
                "seeds",
                "benefit",
                "cost",
                "decisions",
            )
            if k in x
        }
        a.update(ci=x["blocks"]["168"]["percent"], p=x["blocks"]["168"]["p"])
        item["pairs"][key] = a
    return item


def summarize(dest):
    dest.mkdir(parents=True, exist_ok=True)
    data = {}
    for g in GROUPS:
        sub = {}
        for key in TASKS:
            if g == "blind" and key in ("equal", "future", "hierarchy"):
                continue
            d = source(g, key)
            sub[key] = d
        data[g] = sub
    joint = {k: family(data, f) for k, f in TESTS.items()}
    write(dest / "replication.json", joint)
    ui = {"joint": joint, "data": {}, "action": {}}
    table = []
    with (dest / "comparisons.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "group",
                "analysis",
                "comparison",
                "market_hours",
                "loss",
                "ref_loss",
                "gain_pct",
                "week_95_lo",
                "week_95_hi",
                "p",
                "holm_within",
                "assets_won",
                "assets",
            ]
        )
        for group, sub in data.items():
            root = dest / group
            ui["data"][group] = {}
            for key, d in sub.items():
                write(root / (key + ".json"), d)
                if key == "dispatch":
                    continue
                ui["data"][group][key] = short(d)
                for k, v in d["pairs"].items():
                    if "blocks" not in v:
                        continue
                    week = v["blocks"]["168"]
                    writer.writerow(
                        [
                            group,
                            key,
                            k,
                            v["n"],
                            v["model"],
                            v["reference"],
                            v["percent"],
                            *(week["percent"] or ["", ""]),
                            week["p"],
                            v.get("holm", ""),
                            v["wins"],
                            v["assets"],
                        ]
                    )
                    if v.get("monthly"):
                        table.extend(
                            [[group, key, k, m, u] for m, u in zip(sub["v1"]["months"], v["monthly"])]
                        )
            action = pieces(group)
            write(root / "actions.json", action)
            ui["action"][group] = action
            print(group, action["pairs"]["word/base"], flush=True)
    with (dest / "monthly.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "analysis", "comparison", "month_utc", "gain_pct"])
        writer.writerows(table)
    print("browser", emit("research", ui))
    for items in joint.values():
        for x in items:
            print(
                x["id"],
                x["contrast"],
                "adjusted",
                round(x["holm"], 6),
                "supported",
                x["supported"],
                "reversed",
                x["reversed"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DIR)
    summarize(p.parse_args().out)
