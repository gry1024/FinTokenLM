"""Publish offline comparisons of the frozen research models."""

from __future__ import annotations
import sys
import csv
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import ROOT
from cohort.joint import short
from studio.archive import emit


def read(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def main():
    results = {}
    metrics = read("experiments/recovery/results/replication.json")
    latest = read("experiments/recovery/results/transfer_primary.json")
    origin = read("experiments/transfer/results/main.json")
    groups = ("client", "cohort", "early", "transfer")
    for group in groups:
        data = read("experiments/recovery/results/" + group + ".json")
        out = short(data)
        for key, vals in out["pairs"].items():
            tag = metrics if group in ("cohort", "early") else latest if group == "transfer" else {}
            if key in tag:
                vals["holm"] = tag[key]["holm"]
                vals["family"] = "combined" if group != "transfer" else "transfer"
        if group == "transfer":
            out["pairs"]["crps:v1_word/v1_base"]["holm"] = origin["high"]["holm"]
        results[group] = dict(recovery=out)
    if (ROOT / "experiments/recovery/results/prior.json").exists():
        results["prior"] = {"recovery": short(read("experiments/recovery/results/prior.json"))}
    detail = ROOT / "experiments/resolution/results/decomposition.json"
    if detail.exists():
        for g, data in read(detail)["groups"].items():
            results.setdefault(g, {})["resolution"] = short(data)
    channels = ROOT / "experiments/resolution/channels/report.json"
    if channels.exists():
        for group, scores in read(channels)["groups"].items():
            results[group]["resolution"]["channels"] = scores
    doc = read("experiments/prior/results/quarter.json")
    for group in ("transfer", "prior"):
        p = ROOT / "experiments/prior/results" / (group + ".json")
        if not p.exists():
            continue
        d = read(p)
        rows = short(dict(pairs=d["mixtures"], n=d["n"]))
        for key, vals in rows["pairs"].items():
            if key in doc["comparisons"]:
                vals["holm"] = doc["comparisons"][key]["holm"]
                vals["family"] = "combined" if doc["both_panels"] else "transfer"
        results.setdefault(group, {})["quarter"] = rows
        if group == "prior":
            # Reuse the scoring rows. Only the combinations actually estimated
            # in this earlier period may appear in the comparison tabs.
            main = {
                ("ipd:word/base" if k == "next" else "brier:" + k): v
                for k, v in d["separate"].items()
                if k != "word/ratio"
            }
            results[group]["v1"] = short(
                dict(**{k: d[k] for k in ("assets", "months", "hours", "n", "events")}, pairs=main)
            )
            results[group]["same"] = short(dict(pairs={"brier:word/ratio": d["separate"]["word/ratio"]}))
    print("published research results", emit("extensions", results))
    with (ROOT / "data/results/panels/expanded.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "group",
                "task",
                "contrast",
                "market_hours",
                "loss",
                "reference",
                "gain_pct",
                "weekly_low",
                "weekly_high",
                "p",
                "holm",
            ]
        )
        for group, entries in results.items():
            for task, table in entries.items():
                for k, v in table["pairs"].items():
                    w.writerow(
                        [
                            group,
                            task,
                            k,
                            v["n"],
                            v["model"],
                            v["reference"],
                            v["percent"],
                            *(v["ci"] or ["", ""]),
                            v["p"],
                            v.get("holm", ""),
                        ]
                    )


if __name__ == "__main__":
    main()
