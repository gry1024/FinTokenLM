"""A new asset split for testing frozen models on a shared calendar."""
from __future__ import annotations
import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from study.stats import write
from cohort.select_markets import EXCLUDE, assess, universe
from cohort.archives import names as previous, collect
from cohort.early import OUTFILE as EARLY
from engine.market import CACHE, iso
from exp.months import MONTHS
from exp.history import reducer

HOME = CACHE / "transfer"
SALT = "PKUQuantLLM-2025Q2-transfer-v2:"
OUT = Path(__file__).resolve().parent / "records"


def names():
    return json.loads((OUT / "markets.json").read_text())["assets"]


def screen():
    omitted = EXCLUDE | set(previous()) | set(json.loads(EARLY.read_text())["assets"])
    order = sorted(set(universe()) - omitted, key=lambda a: sha256((SALT + a + "USDT").encode()).digest())
    log = []
    selected = []
    for name in order:
        rec = assess(name, "2025-04", HOME)
        log.append(rec)
        if rec["accepted"]:
            selected.append(name)
            print("screen", len(log), len(selected), name, flush=True)
        if len(selected) == 32:
            break
    if len(selected) != 32:
        raise RuntimeError("not enough qualified markets")
    record = dict(assets=selected, screen=log, salt=SALT, excluded=sorted(omitted))
    target = OUT / "markets.json"
    if target.is_file():
        if json.loads(target.read_text()) != record:
            raise ValueError("archived screen no longer reproduces")
    else:
        write(target, record)
    print("selected", " ".join(selected), flush=True)


def build(name):
    reports = []
    prev = None
    for m in MONTHS:
        row, prev = collect(name, m, prev, home=HOME)
        reports.append(row)
        if row["reason"] != "complete":
            break
    write(HOME / "coverage" / f"{name}.json", reports)
    print(name, len(reports), row["reason"], iso(row["finish"]), flush=True)
    return reports


def fetch():
    reducer()
    output = {}
    errors = []
    with ThreadPoolExecutor(2) as pool:
        work = {pool.submit(build, name): name for name in names()}
        for future in as_completed(work):
            name = work[future]
            try:
                output[name] = future.result()
            except Exception as problem:
                print(name, repr(problem)[:155], flush=True)
                errors.append(name)
    if errors:
        raise ValueError(f"Retry requested on {', '.join(errors)}")
    write(OUT / "coverage.json", {name: output[name] for name in names()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rescreen", action="store_true")
    parser.add_argument("--screen-only", action="store_true")
    args = parser.parse_args()
    if args.rescreen or not (OUT / "markets.json").exists():
        screen()
    if not args.screen_only:
        fetch()
