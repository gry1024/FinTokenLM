"""Adapt the independent hourly communication trial to the common receipt viewer."""

from __future__ import annotations
import json
from pathlib import Path
import sys
import gzip
import csv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import ROOT
from studio.archive import emit

FOLDER = ROOT / "experiments/network" / "prospective" / "ledger"


def read(name):
    return json.loads((FOLDER / name).read_text())


def attach(out, source, overview, fields):
    """Run network/prospective/judge.py --replay --save first to audit both parents."""
    if not (FOLDER / "score.json").exists():
        return
    cutoff = overview["until"]
    summary = read("score.json")
    sessions = sorted(summary["status"], key=lambda row: row["origin"])
    states = {s: [] for s in ("settled", "sealed", "absent", "open", "future", "late")}
    times, clocks, saved = {}, [], []
    methods = ["X", "W", "B5", "D5", "Equal", "Count", "B", "B_hub", "B_silence"]
    for row in sessions:
        t = row["origin"]
        if t > cutoff:
            states["future"].append(t)
            continue
        valid_time = row.get("issued_ms", (cutoff + 1) * 1000) <= cutoff * 1000
        if not valid_time:
            states["open" if t + 300 > cutoff else "absent"].append(t)
            continue
        if row["status"] == "late":
            states["late"].append(t)
            continue
        rec = read("calls/" + str(t) + ".json")
        raw = read("pred/" + str(t) + ".json")
        known = row["status"] == "settled" and row["asof_ms"] <= cutoff * 1000
        states["settled" if known else "sealed"].append(t)
        clocks.append(row["issued_ms"] / 1000 - t)
        if known:
            actual = source.realized(t)
        series = []
        for j, symbol in enumerate(raw["assets"]):
            values = [float(actual[k][j]) for k in fields] if known else [None] * len(fields)
            values.extend(raw["p"][key][j] for key in methods)
            series.append(values)
            saved.append([t, symbol, row["issued_ms"], row.get("asof_ms") if known else None, *values])
        times[t] = dict(
            issued=row["issued_ms"],
            observed=row["asof_ms"] if known else None,
            hash=rec["prediction"],
            rows=series,
        )

    name = "pair_network"
    with gzip.open(out / (name + ".csv.gz"), "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["origin_utc_seconds", "asset", "issued_ms", "asof_ms", *fields, *methods])
        w.writerows(saved)
    payload = dict(
        name=name,
        group="pair",
        key="network",
        csv=name,
        folder=str(FOLDER.relative_to(ROOT)),
        assets=source.names,
        gates=source.gates,
        units=source.scales[:, 0],
        columns=[*fields, *methods],
        codes=[],
        records=times,
    )
    print("ledger", name, len(times), emit("ledger/" + name, payload))
    overview["trials"][name] = dict(
        start=sessions[0]["origin"],
        last=sessions[-1]["origin"],
        plan=len(sessions),
        sealed=len(times),
        settled=len(states["settled"]),
        main_plan=len(sessions),
        main_mature=len(states["settled"]),
        status=states,
        lag=np.percentile(clocks, [50, 90, 95, 100]) if clocks else [None] * 4,
    )
