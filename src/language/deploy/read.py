"""Reconstruct the precommitted intervals and score closed targets only."""

from pathlib import Path
from hashlib import sha256
import argparse
import csv
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from language.reading import freeze, peers
from engine.market import GATE, iso

STUDY = HERE / "version.json"
ARMS = ("word", "base", "direct", "raw", "candle")


def load(path):
    return json.loads(path.read_bytes())


def check(path, fp):
    if sha256(path.read_bytes()).hexdigest() != fp:
        raise ValueError(path)


def hourly(cells, t):
    start = t + 300
    left = int(cells[0, 0, 0]) * 15
    if int(cells[0, -1, 0]) * 15 + 15 < t + 3900:
        return None
    i = (start - left) // 15
    a = cells[:, i - 1 : i + 240, 4]
    assert a.shape[1] == 241
    return np.linalg.norm(np.diff(np.log(a), axis=1) * 10000, axis=1)


def reconstruct(t, ref, inputs, tables, cells):
    filename = HERE / "calls" / f"{t}.json"
    status = dict(t=t, status="missing")
    if not filename.exists():
        return status
    call = load(filename)
    stamp, local = call["issued_ms"], call["written_ms"]
    status["delay"] = max(stamp, local) - t * 1000
    pred = HERE / "pred" / filename.name
    assert call["t"] == t and call["valid"] == (
        min(stamp, local) >= 1000 * t and status["delay"] < 300000
    )
    check(pred, call["pred"])
    if not call["valid"]:
        return dict(status, status="late")
    data = load(pred)
    check(STUDY, data["version"])
    assert data["t"] == t and set(data["inputs"]) == {p.name for p in inputs if int(p.stem) <= t}
    for key, fp in data["inputs"].items():
        check(HERE / "cells" / key, fp)
    file = pred.with_suffix(".npz")
    check(file, data["forecast"])
    with np.load(file) as pack:
        assert list(pack["assets"]) == ref["assets"] and pack["origin"] == t
        one = freeze.apply(tables[0], pack)
        two = peers.apply(tables[1], pack)
        for i, r in enumerate(data["rows"]):
            assert r["asset"] == ref["assets"][i] and r["t"] == t
            assert np.isclose(one[i]["previous"], r["previous"])
            assert np.isclose(one[i]["gate_bp"], r["gate_bp"])
            for arm in ARMS:
                check_row = (two if arm in ("raw", "candle") else one)[i][arm]
                for k, value in check_row.items():
                    assert np.allclose(r[arm][k], value, rtol=1e-8, atol=1e-10)
    y = hourly(cells, t)
    if y is not None:
        for r, value in zip(data["rows"], y):
            r["y_bp"] = float(value)
    return dict(
        status, hash=call["pred"], status="settled" if y is not None else "issued", rows=data["rows"]
    )


def grade(rows, arm, calibrated):
    y = np.asarray([v["y_bp"] / v["gate_bp"] for v in rows])
    lower, upper, p90 = np.asarray([v[arm]["adj" if calibrated else "band"] for v in rows]).T
    scale = np.array([r["gate_bp"] for r in rows])
    low, high = lower / scale, upper / scale
    prob = np.array([v[arm]["p_adj" if calibrated else "p"] for v in rows])
    width = high - low
    penalty = 20 * np.maximum(0, np.maximum(low - y, y - high))
    return dict(
        n=len(y),
        cross=int((y > 1).sum()),
        width=float(width.mean()),
        penalty=float(penalty.mean()),
        score=float((width + penalty).mean()),
        below=int((y < low).sum()),
        above=int((y > high).sum()),
        covered=int(((y >= low) & (y <= high)).sum()),
        brier=float(((prob - (y > 1)) ** 2).mean()),
    )


def compare(batch):
    if not batch:
        return None
    rows = [r for x in batch for r in x["rows"]]
    return {arm + suffix: grade(rows, arm, bool(suffix)) for arm in ARMS for suffix in ("", "_adj")}


def review():
    spec = load(STUDY)
    for d in ("files", "parent"):
        for file, fp in spec[d].items():
            check(ROOT / file, fp)
    inputs = sorted((HERE / "cells").glob("1?????????.npz"))
    allcells = []
    for file in inputs:
        with np.load(file) as d:
            g, m = d["g"], d["m"]
            assert d["assets"].tolist() == spec["assets"]
            assert np.array_equal(g[:, 3::4, 4], m[:, :, 4])
            assert np.array_equal(g[:, :, 5].reshape(len(g), -1, 4).sum(-1), m[:, :, 6])
            allcells.append(g)
    if not allcells:
        raise ValueError("no new data")
    cells = np.concatenate(allcells, axis=1)
    assert (np.diff(cells[:, :, 0], axis=1) == 1).all()
    tables = freeze.load(), freeze.load(HERE.parent / "reading" / "peers.json")
    clock = spec["calendar"]
    output = [reconstruct(t, spec, inputs, tables, cells) for t in clock]
    settled = [o for o in output if o["status"] == "settled"]
    hours = [o for o in settled if (o["t"] - clock[0]) % 3600 == 0]
    for o in settled:
        o["stats"] = compare([o])
    return dict(rounds=output, hours=compare(hours), all=compare(settled), arms=ARMS)


def save(bundle):
    (HERE / "report.json").write_text(json.dumps(bundle, allow_nan=False, separators=(",", ":")) + "\n")
    with (HERE / "scores.csv").open("w", newline="") as f:
        k = ("n", "cross", "width", "penalty", "score", "below", "above", "covered", "brier")
        w = csv.writer(f)
        w.writerow(["origin_utc", "model", *k])
        for name, data in [(iso(r["t"]), r.get("stats")) for r in bundle["rounds"]] + [
            (k, bundle[k]) for k in ("hours", "all")
        ]:
            if data:
                for model, d in data.items():
                    w.writerow([name, model, *[d[j] for j in k]])
    from studio.archive import emit

    print("web", emit("bands", bundle))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    summary = review()
    print([(iso(x["t"]), x["status"]) for x in summary["rounds"]])
    for key in ("hours", "all"):
        print(key)
        for name, r in (summary[key] or {}).items():
            print(
                name,
                "n",
                r["n"],
                "covered",
                r["covered"],
                "width",
                round(r["width"], 5),
                "score",
                round(r["score"], 5),
                "brier",
                round(r["brier"], 7),
            )
    if a.save:
        save(summary)
