"""Seal calibrated intervals before the target hour starts. The scorer is a separate program."""

from __future__ import annotations
import argparse
import sys
from pathlib import Path
import time
import os
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from engine.market import BASE, utc, iso, save
from engine.prospect import announce, digest, read
from engine.feed import Tape, arrays, now
from language.reading import freeze, peers

FIRST = utc("2027-01-01T08:15")
LAST = FIRST + 3600
ENDS = LAST + 3900
CLOCK = tuple(range(FIRST, LAST + 1, 900))
ARMS = ("word", "base", "raw", "candle")
STUDY = HERE / "version.json"
WARM = ROOT / "data/live/data"
TABLES = ROOT / "src/language/reading"
ARCHIVE = HERE / "cells"
PRED = HERE / "pred"
CLOSES = tuple(range(FIRST - 900, LAST + 1, 900)) + tuple(t + 3900 for t in CLOCK)


def plan():
    parent = ROOT / "data/live/language/spec.json"
    files = [
        HERE / "先封存上下界.md",
        HERE / "record.py",
        HERE / "read.py",
        parent,
        ROOT / "src/models/units.json",
        *[ROOT / "src/engine" / (k + ".py") for k in ("market", "codec", "feed", "prospect", "grid", "law")],
        *[TABLES / k for k in ("frozen.json", "peers.json", "ranks.py", "freeze.py", "peers.py")],
    ]
    data = sorted(WARM.glob("1?????????.npz"))
    return dict(
        first=FIRST,
        last=LAST,
        calendar=CLOCK,
        assets=BASE,
        files={str(p.relative_to(ROOT)): digest(p) for p in [*data, *files]},
        parent=read(parent)["files"],
    )


def seed():
    paths = sorted(WARM.glob("1?????????.npz")) + sorted(ARCHIVE.glob("1?????????.npz"))
    tape = Tape()
    for p in paths:
        q = arrays(p)
        if q["assets"].tolist() != tape.names:
            raise ValueError("instrument order changed")
        tape.append(q["g"], q["m"])
    return tape


def collect(tape, t):
    if t <= tape.stop:
        return
    old = tape.stop
    tape.update(t)
    save(ARCHIVE / f"{t}.npz", **tape.packet(since=old))
    print(iso(t), "closed market observations", flush=True)


def frozen_reads(tables, pack):
    rows = freeze.apply(tables[0], pack)
    others = peers.apply(tables[1], pack)
    for original, new in zip(rows, others):
        if original["asset"] != new["asset"] or original["t"] != new["t"]:
            raise ValueError("unaligned rows")
        original.update(raw=new["raw"], candle=new["candle"])
    return rows


def issue(tape, t, reader, tables, version):
    ticket = HERE / "calls" / f"{t}.json"
    pred = PRED / ticket.name
    if ticket.exists() or time.time() >= t + 300:
        return
    if t != tape.stop:
        raise ValueError("cutoff differs from last market cell")
    if not pred.exists():
        pack = reader.forecast(tape.view())
        if pack["origin"] != t or list(pack["assets"]) != BASE:
            raise ValueError("wrong inputs")
        out = PRED / f"{t}.npz"
        save(out, **pack)
        with out.open("rb+") as f:
            os.fsync(f.fileno())
        announce(
            pred,
            dict(
                version=version,
                t=t,
                forecast=digest(out),
                inputs={
                    p.name: digest(p) for p in sorted(ARCHIVE.glob("1?????????.npz")) if int(p.stem) <= t
                },
                rows=frozen_reads(tables, pack),
            ),
        )
    stamp = now()
    local = time.time_ns() // 1000000
    valid = 1000 * t <= min(stamp, local) <= max(stamp, local) < 1000 * (t + 300)
    announce(ticket, dict(t=t, issued_ms=stamp, written_ms=local, pred=digest(pred), valid=valid))
    print(iso(t), valid, "sec", (max(stamp, local) - 1000 * t) / 1000, flush=True)


def run(outcomes=False):
    for folder in (ARCHIVE, PRED, HERE / "calls"):
        folder.mkdir(parents=True, exist_ok=True)
    spec = plan()
    if not STUDY.exists():
        if outcomes or time.time() >= FIRST or now() >= 1000 * FIRST:
            raise ValueError("start must be in the future")
        announce(STUDY, spec)
    if read(STUDY) != {**spec, "calendar": list(CLOCK)}:
        raise ValueError("study files changed")
    version = digest(STUDY)
    tape = seed()
    print("version", version, "tape", iso(tape.stop), flush=True)
    if outcomes:
        if now() < 1000 * ENDS or time.time() < ENDS:
            raise ValueError("not all targets are mature")
        collect(tape, ENDS)
        return
    from language.reader import Reader
    import torch

    torch.set_num_threads(2)
    reader = Reader(read(ROOT / "src/models/units.json"), arms=ARMS)
    tables = freeze.load(), freeze.load(TABLES / "peers.json")
    for t in CLOSES:
        if t < tape.stop:
            continue
        while time.time() < t + 300:
            if time.time() < t + 3:
                time.sleep(min(10, t + 3 - time.time()))
                continue
            try:
                if now() < t * 1000:
                    time.sleep(1)
                    continue
                collect(tape, t)
                if t in CLOCK:
                    issue(tape, t, reader, tables, version)
                break
            except Exception as e:
                print(iso(t), type(e).__name__, str(e)[:180], flush=True)
                time.sleep(6)
    print("closed through", iso(tape.stop), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "outcomes"])
    run(p.parse_args().command == "outcomes")
