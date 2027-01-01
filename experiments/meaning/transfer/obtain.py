"""Select markets with April 2026 public archives, with no later availability filter."""

from __future__ import annotations
import argparse
import sys
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from engine.market import CACHE, iso
from cohort.archives import collect
from cohort.select_markets import EXCLUDE, universe, assess
from exp.history import reducer
from study.stats import write

HOME = CACHE / "keep-july"
SALT = "QL5-keep-July:"
EPOCH = "2026-04"
MONTHS = tuple(f"2026-{m:02d}" for m in range(4, 12))
NAMES = HERE / "names.json"
OBSERVED = HERE / "coverage.json"


def load(path=NAMES):
    return json.loads(path.read_text(encoding="utf-8"))


def select():
    excluded = set(EXCLUDE)
    for f in (
        "src/cohort/records/markets",
        "src/cohort/records/early",
        "experiments/transfer/records/markets",
        "experiments/prior/records/markets",
        "experiments/meaning/revision/records/late",
        "experiments/meaning/revision/records/first",
    ):
        excluded.update(load(ROOT / (f + ".json"))["assets"])
    order = sorted(
        set(universe()) - excluded, key=lambda s: sha256((SALT + s + "USDT").encode()).digest()
    )
    if not NAMES.is_file():
        results, assets = [], []
        with ThreadPoolExecutor(3) as pool:
            for b in range(0, len(order), 6):
                for row in pool.map(lambda a: assess(a, EPOCH, HOME), order[b : b + 6]):
                    results.append(row)
                    if row["accepted"]:
                        assets.append(row["asset"])
                        print(len(results), len(assets), assets[-1], flush=True)
                    if len(assets) == 32:
                        break
                if len(assets) == 32:
                    break
        write(
            NAMES, dict(epoch=EPOCH, assets=assets, salt=SALT, excluded=sorted(excluded), screen=results)
        )
    p = load()
    assert p["excluded"] == sorted(excluded)
    assert [x["asset"] for x in p["screen"]] == order[: len(p["screen"])]
    assert [x["asset"] for x in p["screen"] if x["accepted"]] == p["assets"]
    return p["assets"]


def fetch(asset):
    trace, prev = [], None
    for month in MONTHS:
        status, prev = collect(asset, month, prev, home=HOME, epoch=EPOCH)
        trace.append(status)
        if status["reason"] != "complete":
            break
    print(asset, len(trace), trace[-1]["reason"], iso(trace[-1]["finish"]), flush=True)
    return trace


def run(names, workers):
    reducer()
    dct = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(4):
            waiting = {pool.submit(fetch, a): a for a in names if a not in dct}
            for job in as_completed(waiting):
                a = waiting[job]
                try:
                    dct[a] = job.result()
                except Exception as e:
                    print("pending", i, a, str(e)[:200], flush=True)
    if set(names) != set(dct):
        raise RuntimeError("unresolved: " + ",".join(set(names) - set(dct)))
    write(OBSERVED, {k: dct[k] for k in names})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--select", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    markets = select()
    if not a.select:
        if not (HERE / "encoder.npz").is_file():
            raise RuntimeError("freeze the sender first")
        run(markets, a.workers)
