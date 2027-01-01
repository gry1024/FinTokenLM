"""Re-evaluate the recorded 3:1 forecasts against their two signed parents and the tape."""

from __future__ import annotations
import argparse
from pathlib import Path
import sys
import csv
import gzip
import time
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from engine.prospect import digest, read
from prior.issue import probabilities, OUT, SOURCE, FIRST, LAST, ARMS, MIX, spec
from study.record import Observation
from studio.archive import emit

NAME = "live_fusion"
METHODS = [*MIX, *ARMS]
TRUTH = ["rv", "net", "count", "ratio"]


def check(source, cutoff):
    plan = OUT / "spec.json"
    if spec() != read(plan):
        raise ValueError("signed combination or input plan changed")
    states = {k: [] for k in ["absent", "open", "sealed", "late", "settled", "future"]}
    records = {}
    lag = []
    for t in range(FIRST, LAST + 1, 300):
        if t > cutoff:
            states["future"].append(t)
            continue
        receipt = OUT / "calls" / f"{t}.json"
        row = read(receipt) if receipt.is_file() else None
        if row is None or row["issued_ms"] > cutoff * 1000:
            states["absent" if t + 300 <= cutoff else "open"].append(t)
            continue
        file = OUT / "prob" / receipt.name
        record = read(file)
        if (
            digest(plan) != row["study"]
            or digest(file) != row["pred"]
            or record != probabilities(t)
            or record["assets"] != source.names
            or row["origin"] != t
        ):
            raise ValueError(f"unmatched parent for {t}")
        stamp = row["issued_ms"]
        if not row["valid"] or not record["source_ms"] <= stamp < (t + 300) * 1000:
            states["late"].append(t)
            continue
        lag.append(stamp / 1000 - t)
        actual = source.actual.get(t)
        seen = actual["asof_ms"] if actual and actual["asof_ms"] <= cutoff * 1000 else None
        if seen:
            if seen < 1000 * (t + 3900) or actual["end"] != t + 3900:
                raise ValueError("premature target")
            truth = source.realized(t)
        states["settled" if seen else "sealed"].append(t)
        rows = []
        for i, s in enumerate(source.names):
            vals = [float(truth[k][i]) for k in TRUTH] if seen else [None] * len(TRUTH)
            vals += [record["p"][k][i] for k in METHODS]
            rows.append(vals)
        records[t] = dict(issued=stamp, observed=seen, hash=row["pred"], rows=rows)
    status = dict(
        start=FIRST,
        last=LAST,
        plan=(LAST - FIRST) // 300 + 1,
        sealed=len(records),
        settled=len(states["settled"]),
        main_plan=len([t for t in range(FIRST, LAST + 1, 300) if t % 3600 == 0]),
        main_mature=sum(t % 3600 == 0 for t in states["settled"]),
        status=states,
        lag=np.percentile(lag, [50, 90, 95, 100]).tolist() if lag else [None] * 4,
    )
    return status, records


def scores(source, records):
    def one(timestamps):
        rows = [(*row, source.gates[j]) for t in timestamps for j, row in enumerate(records[t]["rows"])]
        if not rows:
            return dict(timestamps=[], n=0)
        a = np.asarray(rows)
        event = a[:, 0] > a[:, -1]
        output = {}
        for j, k in enumerate(METHODS):
            p = a[:, len(TRUTH) + j]
            review = p >= 0.2
            output[k] = dict(
                brier=float(np.mean((event - p) ** 2)),
                checks=int(review.sum()),
                caught=int((event & review).sum()),
                missed=int((event & ~review).sum()),
                false=int((~event & review).sum()),
                expected=float(p.sum()),
            )
        return dict(timestamps=timestamps, n=len(event), events=int(event.sum()), models=output)

    valid = [t for t, v in records.items() if v["observed"]]
    hours = [t for t in valid if t % 3600 == 0]
    return dict(by_hour={str(t): one([t]) for t in hours}, hour=one(hours), all=one(valid))


def export(folder, source, records, status, cutoff):
    out = scores(source, records)
    result = dict(through=cutoff, coverage=status, **out)
    (OUT / "scores.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    with gzip.open(folder / (NAME + ".csv.gz"), "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["origin_utc_seconds", "asset", "issued_ms", "asof_ms", "gate_bp", *TRUTH, *METHODS])
        for t, r in records.items():
            for i, row in enumerate(r["rows"]):
                w.writerow([t, source.names[i], r["issued"], r["observed"], source.gates[i], *row])


def attach(folder, source, overview):
    cutoff = overview["until"]
    status, records = check(source, cutoff)
    export(folder, source, records, status, cutoff)
    payload = dict(
        name=NAME,
        group="live",
        key="fusion",
        csv=NAME,
        folder="experiments/prior/field",
        assets=source.names,
        gates=source.gates,
        units=source.scales[:, 0],
        columns=[*TRUTH, *METHODS],
        codes=[],
        records=records,
    )
    overview["trials"][NAME] = status
    print("ledger", NAME, len(records), emit("ledger/" + NAME, payload))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--until", type=int, default=int(time.time()))
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    src = Observation(ROOT / "data/live")
    status, rows = check(src, args.until)
    print(
        status["sealed"], "sealed,", status["settled"], "settled,", status["main_mature"], "on the hour"
    )
    print(json.dumps(scores(src, rows), indent=2))
    if args.save:
        export(ROOT / "data/results/forward", src, rows, status, args.until)
