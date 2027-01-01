"""Frozen direct and rollout endpoints. The roster includes zero-exposure markets."""

from __future__ import annotations
import csv
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from cohort import results
from cohort.joint import pieces, short
from cohort.panel import store
from study.stats import holm, write
from studio.archive import emit

OUT = Path(__file__).resolve().parent / "results"
ROOT = OUT.parents[1]


def main():
    group = "transfer"
    tasks = {}
    for k in ("v1", "same", "context"):
        results.Experiment(group).run(k)
        tasks[k] = json.loads((store(group) / ("summary-" + k + ".json")).read_text())
        write(OUT / (k + ".json"), tasks[k])
    action = pieces(group)
    write(OUT / "actions.json", action)
    recovery = json.loads((ROOT / "experiments/recovery/results/transfer.json").read_text())
    tests = {
        "input": tasks["v1"]["pairs"]["brier:word/base"],
        "same": tasks["same"]["pairs"]["brier:word/ratio"],
        "complete": tasks["v1"]["pairs"]["brier:raw_word/raw"],
        "high": recovery["pairs"]["crps:v1_word/v1_base"],
    }
    report = {}
    correction = holm([v["blocks"]["168"]["p"] for v in tests.values()])
    for (k, v), p in zip(tests.items(), correction):
        info = v["blocks"]["168"]
        report[k] = {t: v[t] for t in ("n", "model", "reference", "percent", "wins", "assets", "loo")}
        report[k].update(
            ci=info["percent"],
            p=info["p"],
            holm=p,
            months=sum(r > 0 for r in v["monthly"] if r is not None),
        )
        print(k, report[k], flush=True)
    write(OUT / "main.json", report)
    ui = {k: short(v) for k, v in tasks.items()}
    for key, (source, target) in {
        "input": ("v1", "brier:word/base"),
        "same": ("same", "brier:word/ratio"),
        "complete": ("v1", "brier:raw_word/raw"),
    }.items():
        ui[source]["pairs"][target]["holm"] = report[key]["holm"]
    emit("transfer", dict(data=ui, action=action, primary=report))
    with (OUT / "all.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "study",
                "pair",
                "n",
                "model",
                "reference",
                "gain_pct",
                "lo",
                "hi",
                "weekly_p",
                "wins",
                "eligible",
            ]
        )
        for k, s in ui.items():
            for label, v in s["pairs"].items():
                w.writerow(
                    [
                        k,
                        label,
                        v["n"],
                        v["model"],
                        v["reference"],
                        v["percent"],
                        *(v["ci"] or ["", ""]),
                        v["p"],
                        v["wins"],
                        v["assets"],
                    ]
                )


if __name__ == "__main__":
    main()
