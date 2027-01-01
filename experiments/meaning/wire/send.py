"""Send a finite series of raw ten-byte payloads. No labels are read in this program."""

from __future__ import annotations
import sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from engine.market import NEW, blocks, utc, iso, save
from engine.feed import fetch, now
from engine.prospect import digest, read, announce
from language.tape import prepare
from language.lexicon import Lexicon

FIRST = utc("2027-01-01T06:05")
LAST = utc("2027-01-01T08:05")
WARM = FIRST - 900
END = LAST + 3900
CLOCK = range(FIRST, LAST + 1, 300)
BOOK = HERE / "ledger"
DATA = HERE / "data"
ARMS = ("W", "S", "C", "H")
UNIT = read(ROOT / "src/models/units.json")


def plan():
    files = [
        HERE / "发报前.md",
        HERE / "send.py",
        HERE / "tables.py",
        HERE.parent / "W.u16",
        ROOT / "src/models/units.json",
        ROOT / "src/language/weights/lexicon.npz",
        *[
            ROOT / p
            for p in (
                "src/engine/market.py",
                "src/engine/codec.py",
                "src/engine/grid.py",
                "src/engine/feed.py",
                "src/engine/prospect.py",
                "src/language/lexicon.py",
                "src/language/tape.py",
            )
        ],
        *[HERE / (k + ".u16") for k in ("S", "C", "H", "mean")],
    ]
    return dict(
        first=FIRST,
        last=LAST,
        step=300,
        window=[300, 3900],
        assets=NEW,
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in files},
    )


def freeze():
    spec = BOOK / "spec.json"
    if not spec.exists() and time.time() < FIRST:
        BOOK.mkdir(parents=True, exist_ok=True)
        announce(spec, plan())
    if read(spec) != plan():
        raise ValueError("cannot change a trial in progress")
    return digest(spec)


def interval(t):
    return DATA / f"{t}.npz"


def gather(first, t):
    """Fetch closed cells only. Retain both the 15-second stream and the 1m cross-check."""
    begin = WARM - 3900 if first == WARM else first - 300
    with ThreadPoolExecutor(4) as network:
        values = list(network.map(lambda name: fetch(name, begin, t), NEW))
    g, m = map(np.stack, zip(*values))
    for end in range(first, t + 1, 300):
        path = interval(end)
        if not path.exists():
            left = (WARM - 3900 if end == WARM else end - 300) - begin
            save(
                path, g=g[:, left // 15 : (end - begin) // 15], m=m[:, left // 60 : (end - begin) // 60]
            )


def update(t):
    # Fill only market observations. This cannot create a forecast.
    gaps = [j for j in range(WARM, t + 1, 300) if not interval(j).exists()]
    if gaps:
        gather(gaps[0], t)


def history(left, right, trace=None):
    fields = []
    for n in range(max(WARM, left + 300), right + 1, 300):
        f = interval(n)
        if trace is not None:
            trace[str(n)] = digest(f)
        with np.load(f) as z:
            raw = z["g"]
            fields.append(raw[:, raw[0, :, 0] * 15 >= left])
    g = np.concatenate(fields, axis=1)
    if not (g[:, :, 0] * 15 == np.arange(left, right, 15)).all():
        raise ValueError("non-contiguous packet")
    return g


def encode(past, lex):
    out = []
    for raw, a in zip(past, NEW):
        b, t = blocks(raw)
        v, n = b[-12:, 11] / UNIT[a][0], b[-12:, 4] / UNIT[a][2]
        x, k, _, _ = prepare(b, t, UNIT[a])
        _, _, _, w, s = lex.encode(x[-1:], k[-1:])
        speed = (n[-3:].mean() + 0.2) / (n.mean() + 0.2)
        move = np.searchsorted([1, 4, 12, 30, 60, 120, 180], b[-12:, 15].sum(), side="right")
        c = 4 * move + np.searchsorted([0.5, 0.9, 1.5], speed, side="right")
        level = np.searchsorted(
            2.0 ** np.array([-2, -1, -0.5, 0, 0.5, 1, 2]), np.sqrt(np.mean(v * v)), side="right"
        )
        h = 4 * level + np.searchsorted([0.5, 1.0, 2.0], n.mean(), side="right")
        out.append([w[0], s[0], c, h])
    return dict(zip(ARMS, np.asarray(out, "u1").T))


def pack(ids):
    return np.packbits(np.unpackbits(ids[:, None], axis=1)[:, -5:]).tobytes()


def unpack(payload):
    return np.unpackbits(np.frombuffer(payload, "u1")).reshape(16, 5) @ np.array([16, 8, 4, 2, 1], "u1")


def readout(arm, ids=None):
    f = (HERE.parent if arm == "W" else HERE) / (arm + ".u16")
    p = np.fromfile(f, "<u2").reshape(-1, 66)[:, 44:]
    return p[ids] if ids is not None else np.tile(p, (len(NEW), 1))


def issue(t, lex, spec):
    out = BOOK / "calls" / f"{t}.json"
    if out.exists() or time.time() >= t + 300:
        return
    trace = {}
    codes = encode(history(t - 3900, t, trace), lex)
    entries = {}
    for k, ids in codes.items():
        p = BOOK / "packets" / f"{t}.{k.lower()}16"
        blob = pack(ids)
        if not p.exists():
            with p.open("xb") as stream:
                stream.write(blob)
        if p.read_bytes() != blob:
            raise ValueError("different packets")
        entries[k] = dict(file=digest(p), p=readout(k, unpack(blob)).tolist())
    values = BOOK / "pred" / out.name
    row = dict(t=t, inputs=trace, forecasts=entries, mean=readout("mean")[0].tolist(), spec=spec)
    if not values.exists():
        announce(values, row)
    if read(values) != row:
        raise ValueError("the same inputs did not give the same prediction")
    stamp = now()
    local = time.time_ns() // 1_000_000
    ok = min(stamp, local) >= t * 1000 and max(stamp, local) < (t + 300) * 1000
    announce(out, dict(t=t, pred=digest(values), issued_ms=stamp, written_ms=local, valid=ok))
    print(iso(t), "valid", ok, "delay", round(local / 1000 - t, 2), pack(codes["W"]).hex(), flush=True)


def run():
    spec = freeze()
    lex = Lexicon()
    for folder in ("calls", "packets", "pred"):
        (BOOK / folder).mkdir(exist_ok=True)
    for t in range(WARM, END + 1, 300):
        while time.time() < t + 300:
            if time.time() < t + 2:
                time.sleep(min(10, t + 2 - time.time()))
                continue
            try:
                if now() < 1000 * t:
                    time.sleep(1)
                    continue
                update(t)
                if t in CLOCK:
                    issue(t, lex, spec)
                else:
                    print(iso(t), "market data", flush=True)
                break
            except Exception as exc:
                print(iso(t), type(exc).__name__, str(exc)[:160], flush=True)
                time.sleep(5)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("run", "outcomes"))
    args = p.parse_args()
    if args.cmd == "run":
        run()
    else:
        freeze()
        update(min(END, ((now() - 2000) // 300000) * 300))
