"""Replay the 20% decision after daily delayed calibration. No forecasts are trained."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
import numpy as np
from proof.read import Calendar, holm, load, test
from calibration.online import replay

THRESHOLD = 0.20
PRICE = 5
SCALE = 10000
OTHERS = ("raw", "ratio", "base")


def forecasts(meta, z):
    """X and the three quarter-weight mixtures share the same settlement calendar."""
    t, i = np.unique(z["t"].astype("i8"), return_inverse=True)
    a = z["asset"]

    def panel(rows):
        matrix = np.full((len(t), len(meta["assets"])), np.nan)
        matrix[i, a] = rows
        return matrix

    target = panel(z["y"] > 1)
    x = z["p__raw"].astype(float)
    raw = {"raw": x}
    for key in ("word", "ratio", "base"):
        raw[key] = 0.75 * x + 0.25 * z["p__" + key].astype(float)
    calibrated = {}
    for name, p in raw.items():
        _, local, history = replay(t, panel(p), target)
        # The latest settlement timestamp must never exceed the update timestamp.
        if len(history) and np.any(history[:, 1] > history[:, 0]):
            raise ArithmeticError("future result")
        calibrated[name] = local[i, a]
    return raw, calibrated


def policy(p, y):
    hit = p >= THRESHOLD
    yes = int((hit & y).sum())
    no = int((hit & ~y).sum())
    return dict(
        checks=yes + no,
        hits=yes,
        false=no,
        missed=int((~hit & y).sum()),
        brier=float(np.mean(np.square(p - y))),
        expected=float(p.sum()),
    )


def difference(clock, y, candidate, reference):
    """A single paired ledger. Calendar re-inserts zero-weight month-end gaps."""
    advanced, baseline = candidate >= THRESHOLD, reference >= THRESHOLD
    move = advanced.astype("i1") - baseline.astype("i1")
    gain = move * (PRICE * y - 1)
    counts = np.bincount(clock.row, minlength=clock.shape[0])
    hourly = np.bincount(clock.row, weights=gain, minlength=clock.shape[0])
    sim_n = clock.resample(counts)
    sim_g = clock.resample(hourly)
    sim = 1000 * sim_g[sim_n > 0] / sim_n[sim_n > 0]
    per = 1000 * float(gain.mean())
    ci, p = test(sim, per)
    monthly = [int(hourly[clock.month == m].sum()) for m in np.unique(clock.month)]
    plus = move > 0
    minus = move < 0
    return dict(
        add_hits=int((plus & y).sum()),
        lost_hits=int((minus & y).sum()),
        add_false=int((plus & ~y).sum()),
        removed_false=int((minus & ~y).sum()),
        changes=int((move != 0).sum()),
        net_hits=int(move[y].sum()),
        extra_checks=int(move.sum()),
        saved=int(gain.sum()),
        ci_total=[v * len(y) / 1000 for v in ci],
        per1000=per,
        ci=ci,
        p=p,
        monthly=monthly,
    )


def ledger(clock, y, probs):
    scores = {k: policy(p, y) for k, p in probs.items()}
    pairs = {k: difference(clock, y, probs["word"], probs[k]) for k in OTHERS}
    for k, row in pairs.items():
        assert row["saved"] == PRICE * (scores["word"]["hits"] - scores[k]["hits"]) - (
            scores["word"]["checks"] - scores[k]["checks"]
        )
    return dict(models=scores, against=pairs)


def pack(a):
    x = a.astype(a.dtype.newbyteorder("<"), copy=False)
    blob = gzip.compress(x.tobytes(), compresslevel=6, mtime=0)
    return dict(dtype=x.dtype.name, bytes=base64.b64encode(blob).decode("ascii"))


def web_columns(z, p):
    # Integer cutoffs k/10000 are preserved exactly. Never use the truncated scores for Brier.
    cols = dict(
        t=z["t"],
        asset=z["asset"],
        event=(z["y"] > 1).astype("u1"),
        high=(z["previous"] > 1).astype("u1"),
    )
    cuts = np.arange(1, SCALE + 1) / SCALE
    for k, values in p.items():
        encoded = np.searchsorted(cuts, values, side="right").astype("<u2")
        np.testing.assert_array_equal(encoded >= 2000, values >= THRESHOLD)
        cols["p__" + k] = encoded
    return {k: pack(v) for k, v in cols.items()}


def audit(snapshot, actual):
    """BLAS and SciPy can differ in the last few digits of a floating-point average."""
    if isinstance(snapshot, dict):
        if actual.keys() != snapshot.keys():
            raise ValueError("different summary fields")
        for key in snapshot:
            audit(snapshot[key], actual[key])
    elif isinstance(snapshot, list):
        for left, right in zip(snapshot, actual, strict=True):
            audit(left, right)
    elif isinstance(snapshot, float):
        np.testing.assert_allclose(actual, snapshot, rtol=1e-11, atol=1e-13)
    elif snapshot != actual:
        raise ValueError((snapshot, actual))


def output(meta, z, check=False):
    raw, calibrated = forecasts(meta, z)
    clock = Calendar(meta, z, 168)
    y = z["y"] > 1
    before = ledger(clock, y, raw)
    after = ledger(clock, y, calibrated)
    values = after["against"]
    for k, q in zip(OTHERS, holm([values[k]["p"] for k in OTHERS])):
        values[k]["holm"] = q
    doc = dict(
        **meta,
        events=int(y.sum()),
        threshold=THRESHOLD,
        avoidable=PRICE,
        uncalibrated=before,
        calibrated=after,
    )
    for title, v in (("raw", before), ("calibrated", after)):
        for k, u in v["against"].items():
            print(
                title,
                k,
                "hits",
                u["net_hits"],
                "checks",
                u["extra_checks"],
                "saved",
                u["saved"],
                "CI",
                np.round(u["ci_total"], 2),
                "per 1000",
                round(u["per1000"], 4),
                np.round(u["ci"], 4),
                "Holm",
                u.get("holm"),
            )
    group = meta["group"]
    summary = HERE / ("decisions-" + group + ".json")
    js = HERE / ("web-" + group + ".js")
    prefix = 'globalThis.QData["calibrated/' + group + '"]='
    if check:
        # Compare calibrated probabilities to the bundled integer columns independently of gzip version.
        packed = js.read_text(encoding="utf8").strip()
        if not packed.startswith(prefix) or not packed.endswith(";"):
            raise ValueError("web export")
        webpage = json.loads(packed[len(prefix) : -1])
        rows = webpage.pop("columns")
        expected = json.loads(summary.read_text(encoding="utf8"))
        audit(expected, webpage)
        audit(expected, doc)
        if set(rows) != {"t", "asset", "high", "event", *("p__" + k for k in calibrated)}:
            raise ValueError("missing web columns")
        for k, col in rows.items():
            blob = gzip.decompress(base64.b64decode(col["bytes"], validate=True))
            decoded = np.frombuffer(blob, dtype=np.dtype(col["dtype"]).newbyteorder("<"))
            if k.startswith("p__"):
                exact = calibrated[k[3:]]
                np.testing.assert_array_equal(decoded >= 2000, exact >= THRESHOLD)
                assert np.max(np.abs(exact - decoded / float(SCALE))) <= 1 / SCALE + 1e-12
            else:
                np.testing.assert_array_equal(
                    decoded,
                    {"t": z["t"], "asset": z["asset"], "event": y, "high": z["previous"] > 1}[k],
                )
        print("offline replay matched published data")
        return
    summary.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n", encoding="utf8")
    encoded = dict(**doc, columns=web_columns(z, calibrated))
    js.write_text(
        prefix + json.dumps(encoded, allow_nan=False, separators=(",", ":")) + ";\n",
        encoding="utf8",
    )
    print(js.name, js.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["transfer", "prior"])
    parser.add_argument(
        "--check", action="store_true", help="replay locally, compare saved files without writing"
    )
    args = parser.parse_args()
    output(*load(args.group), args.check)
