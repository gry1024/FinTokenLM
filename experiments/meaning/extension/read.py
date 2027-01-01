"""Score the six questions the original transmitter was never trained to answer.
Requires NumPy only. The outcome stream belongs to the original packet archive.
"""

from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None

from meaning.wire.read import LOG, decode, digest, ASSETS, UNIT, ARMS, closed, stamp, summary
from meaning.latequery.questions import events

DATA = HERE.parent / "latequery"


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def endpoints(g):
    # 20 warm-up + 240 history + 20 buffer, then two independent 120-cell halves.
    price = g[:, 279:, 4]
    x = np.diff(np.log(price), axis=1) * 10000
    rv2 = (x * x).reshape(16, 2, 120).sum(-1)
    count = g[:, 280:, 5].reshape(16, 2, 120).sum(-1)
    returns = np.diff(np.log(price[:, ::120]), axis=1) * 10000 / UNIT[:, 0, None]
    return np.column_stack([rv2, count, returns])


def one(t, table, version):
    call = HERE / "calls" / f"{t}.json"
    missed = dict(t=t, status="unavailable")
    if not call.exists():
        return missed
    r = read(call)
    if not r["valid"]:
        return missed
    f = HERE / "readings" / call.name
    if digest(f) != r["pred"]:
        raise ValueError("forecast changed")
    source = LOG / "calls" / call.name
    row = read(f)
    assert row["version"] == version and row["t"] == r["t"] == t
    assert row["source"] == digest(source)
    for rec in (read(source), r):
        assert rec["valid"] and all(
            1000 * t <= rec[k] < 1000 * (t + 300) for k in ("issued_ms", "written_ms")
        )
    codes = {}
    for k in ARMS:
        blob = (LOG / "packets" / f"{t}.{k.lower()}16").read_bytes()
        rec = row["packets"][k]
        assert rec["payload"] == blob.hex()
        codes[k] = decode(blob).tolist()
        assert np.array_equal(rec["p"], table[k][codes[k]])
    assert np.array_equal(row["mean"], table["mean"][0])
    result = dict(
        t=t,
        status="issued",
        delay=max(r["issued_ms"], r["written_ms"]) - 1000 * t,
        codes=codes,
        hex=row["packets"]["W"]["payload"],
    )
    g = closed(t, read(LOG / "pred" / call.name)["inputs"])
    if g is None:
        return result
    raw = endpoints(g)
    y = events(raw)
    outputs = {k: v[codes[k]] if k in ARMS else v for k, v in table.items()}
    scores = {k: np.square(p.astype(float) / 10000 - y).mean(1).tolist() for k, p in outputs.items()}
    result.update(raw=raw.tolist(), scores=scores, status="settled", yes=y.tolist())
    return result


def verify():
    spec = HERE / "version.json"
    req = read(spec)
    for name, fp in req["files"].items():
        if digest(ROOT / name) != fp:
            raise ValueError(name + " differs from the original specification")
    raw = read(DATA / "reader.json")
    table = {k: np.fromfile(DATA / (k + ".u16"), "<u2").reshape(32, 6) for k in ARMS}
    table["mean"] = np.array([raw["prior"]])
    start = req["first"]
    rows = [one(t, table, digest(spec)) for t in range(start, req["last"] + 1, req["cadence"])]
    valid = [r for r in rows if "scores" in r]
    spaced = [r for r in valid if (r["t"] - start) % 3600 == 0]
    return dict(
        assets=ASSETS,
        questions=raw["names"],
        descriptions=raw["descriptions"],
        table={k: t.tolist() for k, t in table.items()},
        rounds=rows,
        issued=sum("hex" in r for r in rows),
        all=summary(valid),
        hours=summary(spaced),
    )


def write(doc):
    (HERE / "report.json").write_text(
        json.dumps(doc, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )
    with (HERE / "scores.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "utc",
                "asset",
                "disjoint",
                "status",
                "delay_ms",
                *ARMS,
                *["Brier_" + k for k in (*ARMS, "mean")],
                "rv2_1",
                "rv2_2",
                "trades_1",
                "trades_2",
                "return_1",
                "return_2",
                *doc["questions"],
            ]
        )
        for r in doc["rounds"]:
            for i, a in enumerate(ASSETS):
                line = [
                    stamp(r["t"]),
                    a,
                    int((r["t"] - doc["rounds"][0]["t"]) % 3600 == 0),
                    r["status"],
                    r.get("delay", ""),
                ]
                if "codes" in r:
                    line.extend(r["codes"][k][i] for k in ARMS)
                if "scores" in r:
                    line.extend(r["scores"][k][i] for k in (*ARMS, "mean"))
                    line.extend([*r["raw"][i], *r["yes"][i]])
                w.writerow(line)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    d = verify()
    print("issued", d["issued"], "of", len(d["rounds"]))
    for tag in ("hours", "all"):
        print(tag, d[tag])
    if args.save:
        write(d)
