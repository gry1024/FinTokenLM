"""Independent calendar extension, June 2023 to July 2024."""

from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import numpy as np

from engine.market import BASE, CACHE, iso
from cohort.select_markets import EXCLUDE, assess, universe
from cohort.archives import names as first, collect
from cohort.early import OUTFILE as EARLY
from transfer.obtain import names as recent
from study.stats import write
from exp.history import reducer

HOME = CACHE / "prior"
SALT = "PKUQuantLLM-2023Q2-prior-v1:"
OUT = Path(__file__).resolve().parent / "records"
MONTHS = [str(np.datetime64("2023-06", "M") + i) for i in range(14)]
EVAL = MONTHS[4:]


def names():
    return json.loads((OUT / "markets.json").read_text())["assets"]


def select():
    omitted = EXCLUDE | set(first()) | set(json.loads(EARLY.read_text())["assets"]) | set(recent())
    order = sorted(
        set(universe()) - omitted, key=lambda a: sha256((SALT + a + "USDT").encode()).digest()
    )
    log, chosen = [], []
    for name in order:
        row = assess(name, MONTHS[0], HOME)
        log.append(row)
        if row["accepted"]:
            chosen.append(name)
            print("screen", len(log), len(chosen), name, flush=True)
        if len(chosen) == 16:
            break
    if len(chosen) != 16:
        raise RuntimeError("insufficient names")
    record = dict(assets=chosen, screen=log, salt=SALT, excluded=sorted(omitted))
    target = OUT / "markets.json"
    if target.exists():
        if json.loads(target.read_text()) != record:
            raise ValueError("archive has changed since the initial screen")
    else:
        write(target, record)


def one(name):
    prev = None
    reports = []
    source = name in BASE
    for m in MONTHS[: -1 if source else None]:
        rep, prev = collect(name, m, prev, home=HOME, epoch=MONTHS[0])
        reports.append(rep)
        if rep["reason"] != "complete":
            break
        if source:
            folder = HOME / "run" / "field" / "year"
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / f"{name}-{m}.npz"
            if not target.exists():
                os.link(HOME / "blocks" / target.name, target)
    write(HOME / "coverage" / (name + ".json"), reports)
    print(name, len(reports), rep["reason"], iso(rep["finish"]), flush=True)
    return reports


def run(workers, group):
    reducer()
    roster = (BASE if group != "clients" else []) + (names() if group != "source" else [])
    errors = []
    with ThreadPoolExecutor(workers) as pool:
        by_id = {pool.submit(one, name): name for name in roster}
        for f in as_completed(by_id):
            try:
                f.result()
            except Exception as exc:
                print("retry", by_id[f], repr(exc)[:201], flush=True)
                errors.append(by_id[f])
    if errors:
        raise RuntimeError("recover unfinished downloads for " + ", ".join(errors))
    paths = {s: HOME / "coverage" / (s + ".json") for s in BASE + names()}
    if all(p.exists() for p in paths.values()):
        write(OUT / "coverage.json", {s: json.loads(p.read_text()) for s, p in paths.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["source", "clients", "all", "select"], default="all")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.group == "select" or not (OUT / "markets.json").is_file():
        select()
    if a.group != "select":
        run(a.workers, a.group)
