"""Read a Q22 archive with Python's standard library. No network, weights or array package."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import struct

BASE = Path(__file__).resolve().parent / "mail"


def open_file(path, kind):
    head, buf = path.read_bytes().split(b"\n", 1)
    meta = json.loads(head)
    if meta["format"] != kind:
        raise ValueError(f"expected {kind}")
    return meta, buf


def bits(buf, start, n):
    for i in range(n):
        v = start + i
        yield (buf[v // 8] >> (7 - v % 8)) & 1


def read(path):
    h, buf = open_file(path, "Q22")
    width = h["bits"]
    size = 44 * (1 << width)
    rows = list(struct.iter_unpack("<22H", buf[:size]))
    x = buf[size:]
    hours = [s + 3600 * k for s, n in h["months"] for k in range(n)]

    def records():
        pos = 0
        for market, n in h["series"]:
            for i in range(n):
                code = 0
                for b in bits(x, pos, width):
                    code = 2 * code + b
                yield market, hours[i], code, rows[code]
                pos += width

    return h, records()


def check(path, actual):
    h, records = read(path)
    y, z = open_file(actual, "Y22")
    if any(h[k] != y[k] for k in ["series", "months"]):
        raise ValueError("date or market mismatch")
    scores = [0] * 22
    n = 0
    for _, _, _, p in records:
        for j, b in enumerate(bits(z, n * 22, 22)):
            scores[j] += (p[j] - 10000 * b) ** 2
        n += 1
    cuts = [0, 8, 13, 16, 19, 22]
    result = [sum(scores[i:j]) / ((j - i) * n * 1e8) for i, j in zip(cuts, cuts[1:])]
    print(h["arm"], n, "market hours", n * 22, "probabilities")
    print("amplitude, speed, body, flow, jump:", *(round(v, 8) for v in result))
    print("Brier", round(sum(result) / 5, 9))


def show(path, symbol, t):
    h, records = read(path)
    wanted = int(datetime.fromisoformat(t).replace(tzinfo=timezone.utc).timestamp()) if t else None
    for name, ts, code, row in records:
        if (not symbol or name == symbol.upper()) and (not t or ts == wanted):
            print(name, datetime.fromtimestamp(ts, timezone.utc).isoformat(), h["arm"], code)
            for key, p in zip(h["fields"], row):
                print(f"{key:24} {p / 100:6.2f}%")
            return
    raise SystemExit("no settled hour with those coordinates")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", nargs="?", type=Path, default=BASE / "W.q22")
    p.add_argument("--asset")
    p.add_argument("--utc", help="UTC example 2026-08-01T00:00")
    p.add_argument("--actual", type=Path)
    a = p.parse_args()
    if a.actual:
        check(a.file, a.actual)
    else:
        show(a.file, a.asset, a.utc)
