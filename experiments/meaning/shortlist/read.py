"""Inspect the two frozen selections per question against the original observations."""

from __future__ import annotations
import argparse
from pathlib import Path
import sys
import json
import csv

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from meaning.shortlist.choose import (
    SPEC,
    TASKS,
    COLUMNS,
    ASSETS,
    ARMS,
    choose,
    FIRST,
    LAST,
    HERE,
    digest,
    specification,
)
from meaning.wire.read import one, stamp


def score(t):
    receipt = HERE / "calls" / f"{t}.json"
    if not receipt.is_file():
        return dict(t=t, status="unrecorded")
    c = json.loads(receipt.read_bytes())
    on_time = (
        t * 1000 <= min(c["issued_ms"], c["written_ms"])
        and max(c["issued_ms"], c["written_ms"]) < (t + 300) * 1000
    )
    plan = HERE / "plans" / receipt.name
    assert c["t"] == t and on_time == c["valid"] and digest(plan) == c["pred"]
    if not on_time:
        return dict(t=t, status="late")
    d = json.loads(plan.read_bytes())
    assert choose(t) == d
    base = one(t)
    assert base["status"] in ("issued", "settled")
    item = dict(
        t=t,
        status=base["status"],
        delay=max(c["issued_ms"], c["written_ms"]) - t * 1000,
        reference=c["pred"],
        tasks={},
        ids=base["codes"],
        payload=base["hex"],
    )
    for q, j in COLUMNS.items():
        entry = dict(arms={})
        y = None
        if base["status"] == "settled":
            y = entry["actual"] = [r[j] for r in base["yes"]]
            entry["quantity"] = [r[{"RV": 0, "N": 1, "J": 4}[q]] for r in base["raw"]]
            entry["random"] = sum(y) / 8
        for arm in ARMS:
            r = d["decisions"][arm]["tasks"][q]
            if y is not None:
                r["hits"] = sum(y[i] for i in r["chosen"])
                r["expected"] = sum(y[i] for i in r["sure"]) + (2 - len(r["sure"])) * sum(
                    y[i] for i in r["tied"]
                ) / len(r["tied"])
                r["missed"] = sum(y) - r["hits"]
            entry["arms"][arm] = r
        item["tasks"][q] = entry
    return item


def summary(rows):
    out = dict(rounds=len(rows), checks=2 * len(rows))
    for q in TASKS:
        entries = [d["tasks"][q] for d in rows]
        out[q] = dict(
            events=sum(sum(e["actual"]) for e in entries),
            random=sum(e["random"] for e in entries),
            arms={
                a: {k: sum(e["arms"][a][k] for e in entries) for k in ("hits", "missed", "expected")}
                for a in ARMS
            },
        )
    return out


def run():
    assert json.loads(SPEC.read_bytes()) == specification()
    entries = [score(t) for t in range(FIRST, LAST + 1, 300)]
    ready = [r for r in entries if r["status"] == "settled"]
    return dict(
        assets=ASSETS,
        tasks=TASKS,
        rounds=entries,
        issued=sum("tasks" in r for r in entries),
        hours=summary([r for r in ready if (r["t"] - FIRST) % 3600 == 0]),
        all=summary(ready),
    )


def save(report):
    (HERE / "report.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n")
    with (HERE / "selections.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "origin_utc",
                "status",
                "disjoint",
                "delay_ms",
                "purpose",
                "arm",
                "first",
                "second",
                "p1",
                "p2",
                "boundary_ties",
                "events",
                "hit",
                "miss",
                "expected_hits",
            ]
        )
        for d in report["rounds"]:
            meta = [stamp(d["t"]), d["status"], int((d["t"] - FIRST) % 3600 == 0), d.get("delay", "")]
            if "tasks" not in d:
                w.writerow(meta + [""] * 11)
                continue
            for q, r in d["tasks"].items():
                for a, info in r["arms"].items():
                    ids = info["chosen"]
                    w.writerow(
                        [
                            *meta,
                            q,
                            a,
                            *[ASSETS[i] for i in ids],
                            *[info["probabilities"][i] / 1e4 for i in ids],
                            "|".join(ASSETS[i] for i in info["tied"]),
                            sum(r["actual"]) if "actual" in r else "",
                            *[info.get(k, "") for k in ("hits", "missed", "expected")],
                        ]
                    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--save", action="store_true")
    a = cli.parse_args()
    z = run()
    for k in ("issued", "hours", "all"):
        print(k, z[k])
    if a.save:
        save(z)
