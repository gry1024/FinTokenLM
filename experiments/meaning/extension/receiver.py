"""An additional, independent recipient. Reads neither prices nor forecast labels.

The process is finite. It exits after the final packet or the run's closing deadline.
"""

from __future__ import annotations
from pathlib import Path
import sys, time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from engine.market import utc, iso
from engine.prospect import announce, digest, read
from engine.feed import now

FIRST = utc("2027-01-01T06:30")
LAST = utc("2027-01-01T08:05")
SOURCE = HERE.parent / "wire" / "ledger"
QUERIES = HERE.parent / "latequery"
TEXT = read(QUERIES / "reader.json")
ARMS = ("W", "S", "C", "H")
TABLE = {k: np.fromfile(QUERIES / (k + ".u16"), "<u2").reshape(32, 6) for k in ARMS}
SPEC = HERE / "version.json"


def decode(content):
    if len(content) != 10:
        raise ValueError("expected ten bytes")
    # 16 consecutive five-bit words, high bits first.
    x = int.from_bytes(content, "big")
    return [(x >> (75 - 5 * i)) & 31 for i in range(16)]


def freeze():
    files = [
        __file__,
        HERE / "收报后.md",
        QUERIES / "reader.json",
        QUERIES / "questions.py",
        SOURCE / "spec.json",
        ROOT / "src/engine/feed.py",
        ROOT / "src/engine/prospect.py",
        *[QUERIES / (k + ".u16") for k in ARMS],
    ]
    mapping = {Path(f).relative_to(ROOT).as_posix(): digest(f) for f in files}
    spec = dict(first=FIRST, last=LAST, cadence=300, files=mapping)
    if not SPEC.exists() and time.time() < FIRST:
        announce(SPEC, spec)
    if read(SPEC) != spec:
        raise RuntimeError("changed plan")
    return digest(SPEC)


def read_packets(t, version):
    source = SOURCE / "calls" / f"{t}.json"
    item = read(source)
    if not item["valid"]:
        raise ValueError("late upstream")
    packages = {}
    for k in ARMS:
        b = (SOURCE / "packets" / f"{t}.{k.lower()}16").read_bytes()
        packages[k] = dict(payload=b.hex(), p=TABLE[k][decode(b)].tolist())
    return dict(t=t, version=version, source=digest(source), packets=packages, mean=TEXT["prior"])


def run():
    version = freeze()
    print("ready", version, flush=True)
    for folder in ("readings", "calls"):
        (HERE / folder).mkdir(exist_ok=True)
    for t in range(FIRST, LAST + 1, 300):
        f = HERE / "calls" / f"{t}.json"
        p = HERE / "readings" / f.name
        if f.exists():
            continue
        time.sleep(max(0, t + 2 - time.time()))
        while time.time() < t + 300:
            if not (SOURCE / "calls" / f.name).exists():
                time.sleep(0.5)
                continue
            try:
                data = read_packets(t, version)
                if not p.exists():
                    announce(p, data)
                assert read(p) == data
                stamp = now()
                local = time.time_ns() // 1_000_000
                valid = t * 1000 <= min(stamp, local) and max(stamp, local) < (t + 300) * 1000
                announce(f, dict(t=t, issued_ms=stamp, written_ms=local, pred=digest(p), valid=valid))
                print(iso(t), "valid", valid, "delay", max(stamp, local) / 1000 - t, flush=True)
                break
            except Exception as e:
                print(iso(t), type(e).__name__, str(e)[:100], flush=True)
                time.sleep(3)
        if not f.exists():
            print(iso(t), "unavailable", flush=True)


if __name__ == "__main__":
    run()
