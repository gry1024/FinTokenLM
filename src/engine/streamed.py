"""Additional readers sharing a closed-data feed. Finite research sessions only."""

from __future__ import annotations
from pathlib import Path
import time, os
import numpy as np
from .market import ROOT, iso
from .prospect import digest, read, receipts, announce
from .feed import arrays, Tape, now


class Window:
    def __init__(self, source, name, first, files, config):
        self.source = Path(source)
        self.dir = self.source / name
        root = self.source / "spec.json"
        ref = read(root)
        if first % 300 != 0 or first < ref["first"] or first > ref["last"]:
            raise ValueError(first)
        info = dict(
            first=first,
            last=ref["last"],
            assets=ref["assets"],
            parent=digest(root),
            files={f.relative_to(ROOT).as_posix(): digest(f) for f in sorted(files)},
            **config,
        )
        for sub in ["pred", "calls"]:
            (self.dir / sub).mkdir(exist_ok=True, parents=True)
        self.spec = self.dir / "spec.json"
        if self.spec.exists():
            if read(self.spec) != info:
                raise ValueError("manifest and installed version differ")
        else:
            if now() >= first * 1000:
                raise ValueError("select a future start")
            announce(self.spec, info)
        self.info = info
        self.next = first
        self.initialise()
        print(
            self.dir.name, self.source.name, digest(self.spec), iso(first), iso(info["last"]), flush=True
        )

    def initialise(self):
        c = receipts(self.dir)
        last = self.dir / "calls" / (str(c[-1]["origin"]) + ".json") if c else self.spec
        self.prev = digest(last)
        self.tape = Tape(names=self.info["assets"])

    def proceed(self, model):
        for p in sorted((self.source / "data").glob("*.npz")):
            if not p.stem.isdecimal():
                continue
            t = int(p.stem)
            if self.tape.stop and self.tape.stop >= t:
                continue
            if t > self.info["last"]:
                return True
            issued = self.source / "calls" / (p.stem + ".json")
            receipt = self.dir / "calls" / issued.name
            first = self.info["first"]
            if first <= t and not issued.exists() and time.time() < t + 300:
                self.next = t
                break
            packet = arrays(p)
            self.tape.append(packet["g"], packet["m"])
            self.next = max(first, t + 300)
            if t < first or time.time() >= t + 300 or receipt.exists() or not issued.exists():
                continue
            parent = read(issued)
            if not parent["valid"]:
                continue
            out = model.forecast(self.tape.view())
            if out["origin"] != t or out["assets"].tolist() != self.info["assets"]:
                raise ValueError("observation mismatch")
            target = self.dir / "pred" / p.name
            tmp = target.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **out)
            tmp.replace(target)
            with target.open("rb+") as file:
                os.fsync(file.fileno())
            data = dict(
                origin=t,
                after=t + 300,
                end=t + 3900,
                parent=digest(issued),
                pred=digest(target),
                previous=self.prev,
            )
            stamp = now()
            data.update(issued_ms=stamp, valid=parent["issued_ms"] <= stamp < (t + 300) * 1000)
            announce(receipt, data)
            self.prev = digest(receipt)
            print(
                self.source.name,
                iso(t),
                "valid",
                data["valid"],
                "latency",
                round(stamp / 1000 - t, 2),
                flush=True,
            )
        return time.time() >= self.info["last"] + 300 or self.tape.stop == self.info["last"]


def run(windows, reader):
    pending = list(windows)
    while pending:
        for q in list(pending):
            try:
                if q.proceed(reader):
                    pending.remove(q)
            except Exception as exc:
                print(q.source.name, type(exc).__name__, str(exc)[:260], flush=True)
                q.initialise()
                q.next = 0
        if pending:
            delay = min(q.next for q in pending) + 6 - time.time()
            time.sleep(max(2.0, min(120.0, delay)))
