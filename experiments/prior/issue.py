"""One finite field experiment. Runs only until the end of the signed source study."""

from __future__ import annotations

import sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from engine.prospect import announce, read, digest
from engine.feed import now
from engine.codec import AT

SOURCE = ROOT / "data/live/language"
OUT = ROOT / "experiments/prior/field"
FIRST = 1798776300
LAST = 1798783200
ARMS = ("raw", "word", "base", "shape", "soft", "candle")
MIX = {"quarter": "word", "no_word": "base", "historical": "shape"}


def spec():
    return dict(
        first=FIRST,
        last=LAST,
        weight=0.25,
        step=300,
        source=digest(SOURCE / "spec.json"),
        plan=digest(ROOT / "experiments/prior/现场约定.md"),
        producer=digest(__file__),
        arms=list(ARMS),
        pairs=MIX,
    )


def probabilities(t):
    src = SOURCE / "calls" / f"{t}.json"
    f = SOURCE / "pred" / f"{t}.npz"
    receipt = read(src)
    if (
        not receipt["valid"]
        or receipt["pred"] != digest(f)
        or not 1000 * t <= receipt["issued_ms"] < 1000 * (t + 300)
    ):
        raise ValueError("missed upstream deadline")
    with np.load(f, allow_pickle=False) as z:
        values = {k: z[k][:, AT].astype(float) for k in ARMS}
        assets = z["assets"].tolist()
    for label, second in MIX.items():
        values[label] = 0.75 * values["raw"] + 0.25 * values[second]
    return dict(
        origin=t,
        assets=assets,
        parent=digest(src),
        source_ms=receipt["issued_ms"],
        p={k: v.tolist() for k, v in values.items()},
    )


def run():
    for folder in ("calls", "prob"):
        (OUT / folder).mkdir(exist_ok=True, parents=True)
    plan = OUT / "spec.json"
    if not plan.exists():
        announce(plan, spec())
    if read(plan) != spec():
        raise ValueError("different study already present")
    for t in range(FIRST, LAST + 1, 300):
        path = OUT / "prob" / f"{t}.json"
        call = OUT / "calls" / path.name
        src = SOURCE / "calls" / path.name
        while not call.exists() and time.time() < t + 300:
            if time.time() < t or not src.exists():
                time.sleep(2)
                continue
            try:
                row = probabilities(t)
                if not path.exists():
                    announce(path, row)
                if row != read(path):
                    raise ValueError("different input")
                stamp = now()
                valid = row["source_ms"] <= stamp < 1000 * (t + 300)
                announce(
                    call,
                    dict(origin=t, issued_ms=stamp, valid=valid, pred=digest(path), study=digest(plan)),
                )
                print(t, "issued", stamp / 1000 - t, valid, flush=True)
            except ValueError as problem:
                print(t, "skip", problem, flush=True)
                break
            except Exception as problem:
                print(t, type(problem).__name__, flush=True)
                time.sleep(5)


if __name__ == "__main__":
    run()
