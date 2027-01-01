"""Earlier transfer study. Fixed rules and separate cache before evaluation."""

from __future__ import annotations
import argparse, time, json, sys
from hashlib import sha256
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import CACHE, BASE, iso
from engine.relay import CLIENTS
from cohort.select_markets import assess, universe, EXCLUDE, OUT
from cohort.archives import names as original, collect
from exp.history import reducer
from study.stats import write

HOME = CACHE / "early"
EPOCH = "2024-04"
MONTHS = [str(np.datetime64(EPOCH, "M") + i) for i in range(16)]
EVAL = MONTHS[4:]
SALT = "PKUQuantLLM-2024Q2-transfer-v1:"
OUTFILE = OUT / "early.json"


def select():
    if OUTFILE.exists():
        return json.loads(OUTFILE.read_text())["assets"]
    omitted = EXCLUDE | set(original())
    queue = sorted(
        set(universe()) - omitted, key=lambda a: sha256((SALT + a + "USDT").encode()).digest()
    )
    assets = []
    log = []
    with ThreadPoolExecutor(2) as pool:
        for j in range(0, len(queue), 4):
            for r in pool.map(lambda a: assess(a, EPOCH, HOME), queue[j : j + 4]):
                log.append(r)
                if r["accepted"]:
                    assets.append(r["asset"])
                if len(assets) == 16:
                    break
            print("screen", len(log), len(assets), " ".join(assets[-3:]), flush=True)
            if len(assets) == 16:
                break
    if len(assets) != 16:
        raise ValueError("Insufficient coverage")
    write(OUTFILE, dict(assets=assets, salt=SALT, excluded=sorted(omitted), screen=log))
    print("clients", " ".join(assets), flush=True)
    return assets


def obtain(s, more=False):
    directory = HOME if not more else CACHE / "detailed"
    directory.mkdir(parents=True, exist_ok=True)
    previous = None
    rows = []
    if more:
        dates = [str(np.datetime64("2025-04", "M") + i) for i in range(16)]
    else:
        dates = MONTHS
    for month in dates:
        r, previous = collect(s, month, previous, directory, dates[0])
        rows.append(r)
        if r["reason"] != "complete":
            break
    write(directory / "coverage" / (s + ".json"), rows)
    print(s, len(rows), rows[-1]["reason"], iso(rows[-1]["finish"]), flush=True)


def run(workers, part):
    reducer()
    more = part == "expand"
    tasks = (
        BASE + CLIENTS
        if more
        else (BASE if part == "base" else select() if part == "clients" else BASE + select())
    )
    errors = []
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(obtain, s, more): s for s in tasks}
        for f in as_completed(jobs):
            try:
                f.result()
            except Exception as e:
                errors.append(jobs[f])
                print("retry", jobs[f], repr(e)[:330], flush=True)
    if errors:
        raise RuntimeError(errors)
    folder = CACHE / "detailed" if more else HOME
    names = tasks if more else BASE + select()
    paths = {s: folder / "coverage" / (s + ".json") for s in names}
    if all(p.exists() for p in paths.values()):
        write(
            OUT / ("details.json" if more else "early-coverage.json"),
            {s: json.loads(p.read_text()) for s, p in paths.items()},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["select", "base", "clients", "all", "expand"])
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.stage == "select":
        select()
    else:
        run(a.workers, a.stage)
