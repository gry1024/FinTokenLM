"""Independent venue. Collect public trades and reconcile with a different exchange feed."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from threading import local

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import CACHE, NEW, ROOT, utc, blocks, save, cells
from exp.history import reducer
from exp.source import download

DIR = CACHE / "other"
SYMBOLS = [s for s in NEW if s not in ("IOST", "IOTA", "LPT", "RSR", "SKL")]
CTX = local()


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def dates(month):
    n = 31 if month == "08" else 30
    return [f"2026-{month}-{i:02d}" for i in range(1, n + 1)]


def executable(name):
    src = ROOT / "src/exp" / (name + ".cpp")
    exe = DIR / (name + "-" + sha(src)[:16])
    if not exe.is_file():
        subprocess.run(["c++", "-O3", "-std=c++17", src, "-o", exe], check=True)
    return exe


def day(s, d):
    file = f"{s}USDT_{d}.csv.gz"
    path = DIR / "day" / file
    if not path.is_file():
        download(f"https://public.bybit.com/spot/{s}USDT/{file}", path)
    return path


def candles(s, start, end):
    file = DIR / "minutes" / f"{s}-{start}-{end}.json"
    if not file.exists():
        if not hasattr(CTX, "client"):
            CTX.client = requests.Session()
        for j in range(6):
            try:
                r = CTX.client.get(
                    "https://api.bybit.com/v5/market/kline",
                    params=dict(
                        category="spot",
                        symbol=s + "USDT",
                        interval="1",
                        start=start * 1000,
                        end=end * 1000 - 1,
                        limit=1000,
                    ),
                    timeout=16,
                )
                r.raise_for_status()
                data = r.json()
                if data["retCode"]:
                    raise ValueError(data["retMsg"])
                rows = data["result"]["list"][::-1]
                if len(rows) != (end - start) // 60:
                    raise ValueError(f"{s} {start} missing official minutes")
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(json.dumps(rows, separators=(",", ":")))
                break
            except (ValueError, requests.RequestException):
                if j == 5:
                    raise
                time.sleep(min(12, 1.6**j))
    return file


def minute_and_trades(s, ds, pool):
    start = utc(ds[0])
    end = utc(ds[-1]) + 86400
    archives = list(pool.map(lambda d: day(s, d), ds))
    paths = list(pool.map(lambda t: candles(s, t, min(t + 60000, end)), range(start, end, 60000)))
    m = np.asarray([row for p in paths for row in json.loads(p.read_text())], float)
    if not np.array_equal(m[:, 0], np.arange(start, end, 60) * 1000):
        raise ValueError(s + " time mismatch")
    stream = ["gzip", "-dc", *archives]
    root = DIR / "tmp"
    root.mkdir(exist_ok=True)
    spot = root / (s + "-close.bin")
    m[:, 4].astype("<f8").tofile(spot)
    with subprocess.Popen(stream, stdout=subprocess.PIPE) as part:
        result = subprocess.run(
            [executable("minute_ties"), spot, str(start // 60)],
            stdin=part.stdout,
            capture_output=True,
            check=True,
        )
        if part.wait():
            raise RuntimeError("gzip read")
    matched = np.frombuffer(result.stdout, dtype="<f8").reshape(-1, 3)
    with subprocess.Popen(stream, stdout=subprocess.PIPE) as part:
        with subprocess.Popen([executable("bybit")], stdin=part.stdout, stdout=subprocess.PIPE) as csv:
            part.stdout.close()
            result = subprocess.run([reducer()], stdin=csv.stdout, capture_output=True, check=True)
            if csv.wait() or part.wait():
                raise ValueError(s + " trade order")
    raw = np.frombuffer(result.stdout, dtype="<f8").reshape(-1, 14)
    g = cells(raw, start, end, previous=m[0, 1])
    meta = dict(days={f.name: sha(f) for f in archives}, minutes={f.name: sha(f) for f in paths})
    return g, m, matched, meta


def reconcile(g, m, matched):
    z = g.reshape(-1, 4, 8)
    valid = z[:, :, 5] > 0
    known = valid.any(1)
    np.testing.assert_array_equal(matched[:, 1], z[:, :, 5].sum(1))
    original = z[:, -1, 4].copy()
    off = m[:, 4]
    prev = np.r_[off[0], off[:-1]]
    high = np.maximum(np.where(valid, z[:, :, 2], -np.inf).max(1), prev)
    low = np.minimum(np.where(valid, z[:, :, 3], np.inf).min(1), prev)
    diff = np.abs(np.column_stack([prev, high, low]) - m[:, 1:4])
    quote = z[:, :, 6].sum(1)
    bad = (
        (diff > 1e-7).any(1)
        | (np.abs(quote - m[:, 6]) > np.maximum(0.002, 5e-7 * quote))
        | np.where(known, matched[:, 0] < 1, np.abs(off - prev) > 1e-7)
    )
    bad[0] = True
    # Resolve last-millisecond ambiguity only at the minute boundary.
    end_ix = np.arange(3, len(g), 4)
    g[end_ix[~bad], 4] = off[~bad]
    observed = g[:, 5] > 0
    observed[end_ix[~bad]] = True
    q = np.maximum.accumulate(np.where(observed, np.arange(len(g)), 0))
    g[~observed, 4] = g[q[~observed], 4]
    empty = g[:, 5] == 0
    g[empty, 1:4] = g[empty, 4, None]
    detail = dict(
        total=len(bad),
        unmatched=int(bad.sum()),
        corrected=int(((np.abs(original - off) > 1e-7) & known & ~bad).sum()),
    )
    return g, bad.reshape(-1, 5).any(1), detail


def prepare(s, month, pool):
    dst = DIR / f"{s}-{month}.npz"
    if dst.exists():
        return
    g, m, matched, meta = minute_and_trades(s, dates(month), pool)
    g, bad, meta["minute_check"] = reconcile(g, m, matched)
    b, t = blocks(g)
    save(dst, b=b, t=t, bad=bad, meta=json.dumps(meta))


def main():
    DIR.mkdir(exist_ok=True, parents=True)
    todo = []
    with ThreadPoolExecutor(4) as pool:
        for s in SYMBOLS:
            for month in ("08", "12"):
                try:
                    prepare(s, month, pool)
                    print(s, month, "complete", flush=True)
                except Exception as e:
                    todo.append((s, month))
                    print("retry", s, month, repr(e)[:200], flush=True)
    if todo:
        raise RuntimeError(todo)


if __name__ == "__main__":
    main()
