"""A one-hour field demonstration of the workstation. Never backfill a forecast."""

from __future__ import annotations
from pathlib import Path
import argparse
import json
import time
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import ROOT, CACHE, GATE, utc, iso
from engine.prospect import digest
from studio.stream import Stream, history_from_study
from studio.archive import emit, text

FIRST = utc("2027-01-01T05:00")
LAST = utc("2027-01-01T06:00")
CLOCK = range(FIRST, LAST + 1, 300)
BOOK = ROOT / "samples/watch"
SOURCE = ROOT / "data/live/language"
DIR = CACHE / "watch-jan01"


def freeze():
    files = [
        BOOK / "约定.md",
        ROOT / "src/studio" / "fieldshift.py",
        ROOT / "src/studio" / "stream.py",
        ROOT / "src/studio" / "watch.py",
        SOURCE / "spec.json",
        ROOT / "experiments/recovery/schedule/calibrate.py",
        ROOT / "experiments/recovery/schedule/workstation/client.json",
    ]
    raw = "".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in files)
    mark = BOOK / "version.sha256"
    if not mark.exists() and time.time() < FIRST:
        mark.write_text(raw)
    if raw != mark.read_text():
        raise ValueError("require the original version")


def selected(t):
    call = SOURCE / "calls" / f"{t}.json"
    file = SOURCE / "pred" / f"{t}.npz"
    if not call.exists():
        return
    src = json.loads(call.read_text(encoding="utf-8"))
    if (
        not src["valid"]
        or not (1000 * t <= src["issued_ms"] < 1000 * (t + 300))
        or src["pred"] != digest(file)
    ):
        return
    with np.load(file) as f:
        rv = np.linalg.norm(f["state"][:, -12:, 0].astype(float), axis=1) / GATE
        return str(f["assets"][np.argmax(rv)]), rv


def issue(desk, t):
    out = BOOK / f"{t}-issued.json"
    if out.exists():
        return
    found = selected(t)
    if not found:
        return
    a, v = found
    desk.follow(a)
    # The shared acquisition process already holds the closed input packet.
    # Reuse it in the ordinary single-market code path without reading a future target.
    desk.cache[a] = history_from_study(a, t)
    if time.time() >= t + 300:
        return
    if not desk.log.known(a, t):
        desk.issue(a, t)
    item = desk.log.details(a, t, include_raw=True)
    with out.open("x", encoding="utf-8") as stream:
        stream.write(text(item))
    info = item["info"]
    print(iso(t), a, info["valid"], "active", info["watch"]["active"], "past", v.max(), flush=True)


def settle(desk):
    for a, t in desk.log.pending():
        if t + 3905 > time.time():
            continue
        # Use a fully closed packet covering exactly the required outcome,
        # otherwise let the desk get the missing public observations itself.
        available = sorted((ROOT / "data/live/data").glob("1*.npz"))
        if available and int(available[-1].stem) >= t + 3900:
            desk.cache[a] = history_from_study(a, int(available[-1].stem))
        elif time.time() < t + 3975:
            continue
        desk.close(a, t)


def field():
    freeze()
    desk = Stream(DIR)
    desk.boot()
    while True:
        now = time.time()
        t = int(now) // 300 * 300
        try:
            if t in CLOCK:
                issue(desk, t)
            settle(desk)
        except Exception as exc:
            print(iso(now), repr(exc)[:180], flush=True)
            time.sleep(6)
        if now >= LAST + 300 and not desk.log.pending():
            break
        if now > LAST + 5400:
            break
        time.sleep(2 if t in CLOCK else 10)
    desk.follow(None)
    release(desk)


def release(desk):
    parts = {}
    index = []
    for t in CLOCK:
        out = BOOK / f"{t}-issued.json"
        status = dict(t=t, status="missing")
        if out.exists():
            item = json.loads(out.read_text(encoding="utf-8"))
            a = item["info"]["asset"]
            final = desk.log.details(a, t, include_raw=True)
            if any(item[k] != final[k] for k in ("past_15s", "info", "pred")):
                raise ValueError("forecast differs from the earlier receipt")
            (BOOK / f"{t}.json").write_text(text(final))
            status.update(
                source=digest(SOURCE / "calls" / f"{t}.json"),
                asset=a,
                issued=digest(out),
                receipt=digest(BOOK / f"{t}.json"),
                status=("closed" if final["answer"] else "pending")
                if item["info"]["valid"]
                else "invalid",
            )
            parts[t] = final
        index.append(status)
    (BOOK / "summary.json").write_text(json.dumps(index, indent=2) + "\n")
    print(len(parts), "receipts", emit("watch", parts), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("issue", "settle", "export"))
    a = p.parse_args()
    if a.action == "issue":
        field()
    elif a.action == "settle":
        desk = Stream(DIR)
        settle(desk)
        release(desk)
    else:
        release(Stream(DIR))
