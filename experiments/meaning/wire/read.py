"""Read ten bytes and verify all 22 long-window outcomes directly from closed cells.
No model weights, network clients or training cache required. Only NumPy.
"""

from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import argparse
import csv
import json
from datetime import datetime, timezone
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOG = HERE / "ledger"
SPEC = LOG / "spec.json"
STUDY = json.loads(SPEC.read_bytes())
ASSETS = STUDY["assets"]
FIRST = STUDY["first"]
LAST = STUDY["last"]
START = FIRST - 900
ARMS = "W", "C", "S", "H"
UNIT = np.asarray([json.loads((ROOT / "src/models/units.json").read_bytes())[s] for s in ASSETS])
BANDS = [
    [0.45, 0.65, 0.85, 1, 1.3, 1.6, 2.2, 3],
    [0.35, 0.66, 1, 1.75, 3],
    [-0.7, 0, 0.7],
    [-0.3, 0, 0.3],
    [0.3, 0.5, 0.75],
]
NAMES = ["amplitude", "count", "body", "flow", "jump"]
KEYS = [k + ">" + str(x) for k, cuts in zip(NAMES, BANDS) for x in cuts]
WEIGHTS = np.concatenate([np.full(len(b), 1 / (5 * len(b))) for b in BANDS])
TABLE = {
    k: np.fromfile((HERE.parent if k == "W" else HERE) / (k + ".u16"), "<u2").reshape(-1, 66)[:, 44:]
    for k in (*ARMS, "mean")
}


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def stamp(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


def decode(blob):
    if len(blob) != 10:
        raise ValueError("expected exactly 10 bytes")
    bits = np.unpackbits(np.frombuffer(blob, "u1")).reshape(16, 5)
    return bits @ np.array([16, 8, 4, 2, 1], dtype="u1")


def receive(f):
    ids = decode(f.read_bytes())
    print("USDT   word   hourly volatility > prior    hourly trades > prior")
    for name, i in zip(ASSETS, ids):
        print(f"{name:<7} W{i:02} {TABLE['W'][i, 3] / 100:20.2f}% {TABLE['W'][i, 10] / 100:22.2f}%")


def closed(t, expected):
    first = max(START, t - 3600)
    past = list(range(first, t + 1, 300))
    future = list(range(t + 300, t + 3901, 300))
    if set(expected) != set(map(str, past)):
        raise ValueError("missing input evidence")
    cells = []
    for j in past + future:
        path = HERE / "data" / f"{j}.npz"
        if j <= t and digest(path) != expected[str(j)]:
            raise ValueError("market input mismatch")
        if j > t and not path.exists():
            return None
        with np.load(path) as z:
            g, m = z["g"], z["m"]
        assert np.array_equal(g[:, 3::4, 4], m[:, :, 4])
        assert np.array_equal(g[:, :, 5].reshape(16, -1, 4).sum(2), m[:, :, 6])
        cells.append(g[:, g[0, :, 0] * 15 >= t - 3900])
    g = np.concatenate(cells, axis=1)
    assert (g[:, :, 0] * 15 == np.arange(t - 3900, t + 3900, 15)).all()
    return g


def realized(g):
    def stats(s):
        q = g[:, s : s + 240]
        price = g[:, s - 1 : s + 240, 4]
        returns = np.diff(np.log(price), axis=1) * 1e4 / UNIT[:, None, 0]
        vol = np.linalg.norm(returns, axis=1)
        trades = q[:, :, 5].sum(1).astype("i8")
        body = np.log(price[:, -1] / price[:, 0]) * 1e4 / UNIT[:, 0] / (vol + 0.1)
        flow = q[:, :, 7].sum(1) / (q[:, :, 6].sum(1) + 0.1 * UNIT[:, 1])
        peak = np.max(np.abs(returns), axis=1) / (vol + 0.1)
        return vol, trades, body, flow, peak

    prev, num, _, _, _ = stats(20)
    v, n, b, f, j = stats(280)
    rel = (v / np.sqrt(12) + 0.1) / (prev / np.sqrt(12) + 0.1)
    speed = (n + 2.4 * UNIT[:, 2]) / (num + 2.4 * UNIT[:, 2])
    raw = np.column_stack([rel, speed, b, f, j])
    yes = np.column_stack([raw[:, k] > x for k, cuts in enumerate(BANDS) for x in cuts])
    # Integer equality is not "greater than". Use the same rational thresholds as the historical audit.
    twice = np.rint(2 * UNIT[:, 2]).astype("i8")
    assert np.array_equal(twice, 2 * UNIT[:, 2])
    for i, x in enumerate([35, 66, 100, 175, 300]):
        yes[:, 8 + i] = 100 * (5 * n + 6 * twice) > x * (5 * num + 6 * twice)
    yes[:, 14] = g[:, -1, 4] > g[:, 279, 4]
    return raw, yes.astype("u1")


def one(t):
    file = LOG / "calls" / f"{t}.json"
    if not file.exists():
        return dict(t=t, status="missed")
    info = json.loads(file.read_bytes())
    pred = LOG / "pred" / file.name
    assert info["t"] == t and info["pred"] == digest(pred)
    d = json.loads(pred.read_bytes())
    assert d["t"] == t and d["spec"] == digest(SPEC)
    ok = all(1000 * t <= info[key] < (t + 300) * 1000 for key in ("issued_ms", "written_ms"))
    if not ok or not info["valid"]:
        return dict(t=t, status="late")
    codes = {}
    readings = {}
    row = dict(
        t=t,
        delay=max(info["issued_ms"], info["written_ms"]) - t * 1000,
        status="issued",
        hash=info["pred"],
    )
    for k in ARMS:
        p = LOG / "packets" / f"{t}.{k.lower()}16"
        rec = d["forecasts"][k]
        assert digest(p) == rec["file"]
        ids = decode(p.read_bytes())
        if k == "W":
            row["hex"] = p.read_bytes().hex()
        assert np.array_equal(TABLE[k][ids], rec["p"])
        readings[k] = TABLE[k][ids].astype(float) / 10000
        codes[k] = ids.tolist()
    assert np.array_equal(TABLE["mean"][0], d["mean"])
    readings["mean"] = np.tile(TABLE["mean"], (16, 1)).astype(float) / 10000
    row.update(codes=codes)
    g = closed(t, d["inputs"])
    if g is None:
        return row
    raw, y = realized(g)
    scores = {k: ((p - y) ** 2) @ WEIGHTS for k, p in readings.items()}
    row.update(
        raw=raw.tolist(),
        yes=y.tolist(),
        scores={k: x.tolist() for k, x in scores.items()},
        status="settled",
    )
    return row


def summary(rows):
    if not rows:
        return None
    scores = {k: float(np.mean([r["scores"][k] for r in rows])) for k in (*ARMS, "mean")}
    each = np.mean([np.mean(r["scores"]["W"]) < np.mean(r["scores"]["C"]) for r in rows])
    return dict(
        rounds=len(rows),
        n=16 * len(rows),
        scores=scores,
        wins=int(round(each * len(rows))),
        gains={k: 100 * (1 - scores["W"] / v) for k, v in scores.items() if k != "W" and v > 0},
    )


def verify():
    for name, fp in STUDY["files"].items():
        if digest(ROOT / name) != fp:
            raise ValueError(name + " differs from the signed plan")
    rows = [one(t) for t in range(FIRST, LAST + 1, 300)]
    paid = [v for v in rows if v["status"] == "settled"]
    anchors = [v for v in paid if (v["t"] - FIRST) % 3600 == 0]
    return dict(
        assets=ASSETS,
        keys=KEYS,
        bands=BANDS,
        rounds=rows,
        issued=sum("codes" in r for r in rows),
        hours=summary(anchors),
        all=summary(paid),
    )


def write(doc):
    (HERE / "report.json").write_text(
        json.dumps(doc, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    with (HERE / "scores.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "origin_utc",
                "disjoint",
                "name",
                "status",
                "delay_ms",
                *ARMS,
                *["Brier_" + k for k in (*ARMS, "mean")],
                *NAMES,
                *KEYS,
            ]
        )
        for r in doc["rounds"]:
            t = r["t"]
            for i, a in enumerate(ASSETS):
                row = [stamp(t), int((t - FIRST) % 3600 == 0), a, r["status"], r.get("delay", "")]
                if "codes" in r:
                    row.extend(r["codes"][k][i] for k in ARMS)
                if "scores" in r:
                    row.extend(r["scores"][k][i] for k in (*ARMS, "mean"))
                    row.extend(r["raw"][i])
                    row.extend(r["yes"][i])
                w.writerow(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    p.add_argument("--receive", type=Path)
    a = p.parse_args()
    if a.receive:
        receive(a.receive)
    else:
        record = verify()
        print("issued", record["issued"], "out of", len(record["rounds"]))
        for name in ("hours", "all"):
            print(name, record[name])
        if a.save:
            write(record)
