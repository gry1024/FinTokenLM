"""Attach a bounded sequence forecast to closed public observations from forward.py."""

from __future__ import annotations
from pathlib import Path
from argparse import ArgumentParser
import os, time, sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import torch
from engine.market import ROOT, utc, iso, save
from engine.feed import now, arrays, Tape
from engine.runtime import Engine
from engine.prospect import read, digest, announce, receipts
from language.fit import ckpt, SEEDS
from language.reader import ARMS, DRAWS, Reader


def specification(folder, start):
    source = folder / "spec.json"
    primary = read(source)
    if start % 300 or not primary["first"] <= start <= primary["last"]:
        raise ValueError("time outside the source")
    src = [
        "src/language/" + k + ".py"
        for k in [
            "tape",
            "dataset",
            "stream",
            "lexicon",
            "model",
            "fit",
            "generate",
            "reader",
            "forward",
        ]
    ]
    src += ["src/language/weights/lexicon.npz", "docs/续写前瞻.md"]
    files = [ROOT / k for k in src] + [ckpt(a, "fit", s) for a in ARMS for s in SEEDS]
    return dict(
        parent=digest(source),
        first=start,
        last=primary["last"],
        draws=DRAWS,
        seeds=list(SEEDS),
        variants=list(ARMS),
        assets=primary["assets"],
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in files},
    )


def run(folder, start):
    out = folder / "language"
    for name in ("calls", "pred"):
        (out / name).mkdir(exist_ok=True, parents=True)
    cfg = specification(folder, start)
    spec = out / "spec.json"
    if spec.exists():
        if read(spec) != cfg:
            raise ValueError("the installed version differs from the study")
    else:
        if now() >= 1000 * start:
            raise ValueError("use a future start")
        announce(spec, cfg)
    prev = digest(spec)
    reader = Reader(Engine().units)
    tape = Tape()
    print("language", prev, iso(start), iso(cfg["last"]), flush=True)
    for prior in receipts(out):
        prev = digest(out / "calls" / f"{prior['origin']}.json")
    while True:
        try:
            for path in sorted((folder / "data").glob("*.npz")):
                t = int(path.stem)
                if tape.stop is not None and t <= tape.stop:
                    continue
                if t > cfg["last"]:
                    return
                call = folder / "calls" / f"{t}.json"
                closed = out / "calls" / call.name
                if t >= start and not call.exists() and time.time() < t + 300:
                    break
                z = arrays(path)
                tape.append(z["g"], z["m"])
                if t < start or closed.exists() or not call.exists() or time.time() >= t + 300:
                    continue
                parent = read(call)
                if not parent["valid"]:
                    continue
                pack = reader.forecast(tape.view())
                if pack["origin"] != t:
                    raise ValueError("data cutoff mismatch")
                file = out / "pred" / f"{t}.npz"
                save(file, **pack)
                with file.open("rb+") as stream:
                    os.fsync(stream.fileno())
                info = dict(
                    origin=t,
                    after=t + 300,
                    end=t + 3900,
                    parent=digest(call),
                    pred=digest(file),
                    previous=prev,
                )
                stamp = now()
                info.update(issued_ms=stamp, valid=parent["issued_ms"] <= stamp < (t + 300) * 1000)
                announce(closed, info)
                prev = digest(closed)
                print(iso(t), "valid", info["valid"], "latency", round(stamp / 1000 - t, 2), flush=True)
            if time.time() >= cfg["last"] + 300 or tape.stop == cfg["last"]:
                return
            next_at = max(start, (tape.stop + 300 if tape.stop is not None else start))
            time.sleep(max(2.0, min(120.0, next_at + 5 - time.time())))
        except Exception as exc:
            print(type(exc).__name__, str(exc)[:200], flush=True)
            time.sleep(4)
            tape = Tape()
            rows = receipts(out)
            prev = digest(out / "calls" / f"{rows[-1]['origin']}.json" if rows else spec)


if __name__ == "__main__":
    torch.set_num_threads(2)
    p = ArgumentParser()
    p.add_argument("--start", required=True)
    p.add_argument("--source", type=Path, default=ROOT / "data/live")
    a = p.parse_args()
    run(a.source, utc(a.start))
