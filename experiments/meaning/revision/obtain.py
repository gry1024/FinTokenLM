"""Select two unused spot panels before extracting any later-month data."""

from __future__ import annotations
import argparse
from hashlib import sha256
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys, json

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from cohort.select_markets import EXCLUDE, assess, universe
from cohort.archives import collect
from engine.market import CACHE, iso
from exp.history import reducer
from study.stats import write

PANEL = {"late": "2025-04", "first": "2024-04"}
OUT = HERE / "records"
FOLDER = lambda g: CACHE / ("revision-" + g)


def path(g):
    return OUT / (g + ".json")


def info(p):
    return json.loads(p.read_text(encoding="utf-8"))


def select():
    omit = set(EXCLUDE)
    for p in (
        "src/cohort/records/markets.json",
        "src/cohort/records/early.json",
        "experiments/transfer/records/markets.json",
        "experiments/prior/records/markets.json",
    ):
        omit.update(info(ROOT / p)["assets"])
    for group, epoch in PANEL.items():
        salt = "QL5-revision-" + epoch + ":"
        order = sorted(
            set(universe()) - omit, key=lambda a: sha256((salt + a + "USDT").encode()).digest()
        )
        if not path(group).exists():
            accepted, events = [], []
            with ThreadPoolExecutor(3) as pool:
                for start in range(0, len(order), 6):
                    for r in pool.map(
                        lambda a: assess(a, epoch, FOLDER(group)), order[start : start + 6]
                    ):
                        events.append(r)
                        if r["accepted"]:
                            accepted.append(r["asset"])
                            print(group, len(events), len(accepted), accepted[-1], flush=True)
                        if len(accepted) == 16:
                            break
                    if len(accepted) == 16:
                        break
            if len(accepted) != 16:
                raise RuntimeError("insufficient listings")
            write(
                path(group),
                dict(epoch=epoch, salt=salt, assets=accepted, excluded=sorted(omit), screen=events),
            )
        r = info(path(group))
        assert r["excluded"] == sorted(omit) and not (omit & set(r["assets"]))
        assert [v["asset"] for v in r["screen"]] == order[: len(r["screen"])]
        omit.update(r["assets"])


def months(group):
    return [str(np.datetime64(PANEL[group], "M") + k) for k in range(16)]


def fetch(group, symbol):
    home = FOLDER(group)
    prev = None
    rows = []
    for m in months(group):
        r, prev = collect(symbol, m, prev, home=home, epoch=PANEL[group])
        rows.append(r)
        if r["reason"] != "complete":
            break
    print(group, symbol, len(rows), r["reason"], iso(r["finish"]), flush=True)
    return rows


def run(workers):
    reducer()
    with ThreadPoolExecutor(workers) as pool:
        for group in PANEL:
            names = info(path(group))["assets"]
            rows = {}
            for cycle in range(3):
                jobs = {pool.submit(fetch, group, s): s for s in names if s not in rows}
                for job in as_completed(jobs):
                    s = jobs[job]
                    try:
                        rows[s] = job.result()
                    except Exception as e:
                        print("retry", cycle + 1, s, repr(e), flush=True)
                if len(rows) == len(names):
                    break
            if len(rows) != len(names):
                raise RuntimeError("still missing " + str(set(names) - rows.keys()))
            write(OUT / (group + "-coverage.json"), {s: rows[s] for s in names})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--sample-only", action="store_true")
    a = p.parse_args()
    select()
    if not a.sample_only:
        run(a.workers)
