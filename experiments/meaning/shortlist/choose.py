"""Finite receipt of ten-byte market messages. No outcome, cross-asset features or live quotes enter here."""

from hashlib import sha256
from datetime import datetime, timezone
from pathlib import Path
import json
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None

from meaning.wire.read import ASSETS, TABLE, LOG, ARMS, decode, KEYS, digest

FIRST = int(datetime(2027, 1, 1, 7, 5, tzinfo=timezone.utc).timestamp())
LAST = FIRST + 3600
TASKS = {"RV": "amplitude>1.3", "N": "count>1.75", "J": "jump>0.5"}
COLUMNS = {q: KEYS.index(name) for q, name in TASKS.items()}
SPEC = HERE / "version.json"


def specification():
    local = [
        Path(__file__),
        HERE / "先选再看.md",
        LOG / "spec.json",
        LOG.parent / "read.py",
        HERE.parent / "W.u16",
        *(LOG.parent / (k + ".u16") for k in ARMS if k != "W"),
        ROOT / "src/engine/feed.py",
        ROOT / "src/engine/prospect.py",
    ]
    return dict(
        first=FIRST,
        last=LAST,
        assets=ASSETS,
        questions=TASKS,
        columns=COLUMNS,
        files={f.relative_to(ROOT).as_posix(): digest(f) for f in local},
    )


def tie_order(t, question):
    def key(i):
        return sha256(f"2027-01-01/{t}/{question}/{ASSETS[i]}".encode()).hexdigest()

    return sorted(range(16), key=key)


def pick(probabilities, order):
    ranked = sorted(order, key=lambda i: -probabilities[i])
    boundary = probabilities[ranked[1]]
    top = [i for i in ranked if probabilities[i] > boundary]
    ties = [i for i in ranked if probabilities[i] == boundary]
    return dict(chosen=ranked[:2], sure=top, tied=ties, probabilities=probabilities)


def choose(t):
    source = LOG / "calls" / f"{t}.json"
    snap = json.loads(source.read_bytes())
    if snap["t"] != t or not snap["valid"]:
        raise ValueError("upstream receipt not valid")
    order = {q: tie_order(t, q) for q in TASKS}
    decisions = {}
    for arm in ARMS:
        data = (LOG / "packets" / f"{t}.{arm.lower()}16").read_bytes()
        codes = decode(data)
        scores = TABLE[arm][codes]
        tasks = {q: pick(scores[:, j].tolist(), order[q]) for q, j in COLUMNS.items()}
        decisions[arm] = dict(payload=data.hex(), tasks=tasks)
    return dict(t=t, version=digest(SPEC), upstream=digest(source), order=order, decisions=decisions)


def run():
    from engine.prospect import announce, read
    from engine.feed import now

    if time.time() < FIRST and not SPEC.exists():
        announce(SPEC, specification())
    if read(SPEC) != specification():
        raise ValueError("the issue protocol has changed")
    print("ready", digest(SPEC), flush=True)
    for name in ("plans", "calls"):
        (HERE / name).mkdir(exist_ok=True)
    for t in range(FIRST, LAST + 1, 300):
        done = HERE / "calls" / f"{t}.json"
        file = HERE / "plans" / done.name
        origin = LOG / "calls" / done.name
        time.sleep(max(0, t + 1 - time.time()))
        while time.time() < t + 300 and not done.exists():
            if not origin.exists():
                time.sleep(0.5)
                continue
            try:
                if not read(origin)["valid"]:
                    break
                plan = choose(t)
                if not file.exists():
                    announce(file, plan)
                if read(file) != plan:
                    raise RuntimeError("stored selection differs")
                stamp = now()
                wall = time.time_ns() // 1_000_000
                valid = t * 1000 <= min(stamp, wall) and max(stamp, wall) < (t + 300) * 1000
                announce(
                    done, dict(t=t, issued_ms=stamp, written_ms=wall, pred=digest(file), valid=valid)
                )
                picks = {
                    q: [ASSETS[j] for j in r["chosen"]]
                    for q, r in plan["decisions"]["W"]["tasks"].items()
                }
                print(t, valid, round(max(stamp, wall) / 1000 - t, 2), picks, flush=True)
            except Exception as exc:
                print(t, type(exc).__name__, str(exc)[:140], flush=True)
                time.sleep(3)
        if not done.exists():
            print(t, "unavailable", flush=True)


if __name__ == "__main__":
    run()
