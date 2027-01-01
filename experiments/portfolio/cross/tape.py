"""Read the verified daily archives. Time fields become Unix microseconds."""
from datetime import datetime, timezone
import csv
import gzip
import io
import zipfile
import hashlib
import json
import os

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
from fetch import HERE, RAW

US = 1_000_000
TA = np.dtype([("time", "<i8"), ("seq", "<i8"), ("p", "<f8"), ("qty", "<f8"),
               ("q", "<f8"), ("side", "U4"), ("rpi","i1")])


def utc(t):
    return datetime.fromtimestamp(int(t) / US, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")


def stream(path):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z, z.open(path.with_suffix(".csv").name) as f:
            for k, p, n, q, t, maker, _ in csv.reader(io.TextIOWrapper(f)):
                yield int(t), int(k), float(p), float(n), float(q), "sell" if maker == "True" else "buy", -1
    else:
        with gzip.open(path, "rt") as f:
            x = csv.reader(f)
            assert next(x) == ["id", "timestamp", "price", "volume", "side", "rpi"]
            for k, t, p, n, side, flag in x:
                yield int(t)*1000, int(k), float(p), float(n), float(p)*float(n), side, int(flag)


def panels():
    cases = json.loads((HERE.parent / "results" / "cases.json").read_text(encoding="utf8"))["cases"]
    with (HERE / "sources.csv").open(encoding="utf8", newline="") as f:
        sources = list(csv.DictReader(f))
    for case in cases:
        tapes = {}
        for row in sources:
            if row["asset"] != case["asset"]:
                continue
            path = RAW / row["url"].split("/")[-1]
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"archive mismatch for {path}")
            x = np.fromiter(stream(path), dtype=TA).view(np.recarray)
            if np.any(np.diff(x.time) < 0):
                raise ValueError("Archive not chronological")
            if np.any(np.diff(x.seq) != 1):
                raise ValueError("Nonconsecutive IDs")
            tapes[row["venue"]] = x
        yield case, tapes


def cuts(x, a, b):
    return x[np.searchsorted(x.time, a):np.searchsorted(x.time, b)]


def at(x, times):
    ix = np.searchsorted(x.time, times) - 1
    if np.any(ix < 0):
        raise ValueError("need earlier price")
    return x[ix]
