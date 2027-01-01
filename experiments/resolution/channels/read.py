"""Reproduce the two-input factorial comparison. Only NumPy is required."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from proof.read import Calendar, load, holm

HERE = Path(__file__).resolve().parent
GROUPS = ("cohort", "early", "transfer", "prior")
MAIN = ("intensity", "direction", "contrast")


def collect(group, meta, rows):
    from engine.market import CACHE

    chunks = []
    for month in meta["months"]:
        path = CACHE / group / "forecasts" / month / "crossed.npz"
        with np.load(path) as f:
            assert f["assets"].tolist() == meta["assets"]
            i, j = np.nonzero(np.isfinite(f["y"]))
            chunks.append(
                {
                    "t": f["t"][i].astype("u4"),
                    "asset": j.astype("u1"),
                    "y": f["y"][i, j],
                    "I": f["p__fine_I"][i, j].astype("f"),
                    "D": f["p__fine_D"][i, j].astype("f"),
                }
            )
    data = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    for k in ("t", "asset"):
        assert np.array_equal(rows[k], data[k])
    assert np.allclose(rows["y"], data.pop("y"), atol=1e-5)
    np.savez_compressed(HERE / (group + ".npz"), **data)


def score(group, pack=False):
    meta, rows = load(group)
    if pack:
        collect(group, meta, rows)
    with (
        np.load(HERE / (group + ".npz")) as new,
        np.load(HERE.parent / "results" / (group + ".npz")) as old,
    ):
        for k in ("t", "asset"):
            assert np.array_equal(rows[k], new[k]) and np.array_equal(old[k], rows[k])
        p = dict(M=old["p__minute19"], I=new["I"], D=new["D"], B=old["p__minute_word"])
    y = rows["y"] > 1
    loss = {k: (x.astype(float) - y) ** 2 for k, x in p.items()}
    M, I, D, B = loss.values()
    ix = Calendar(meta, rows, 168)
    pairs = {
        "intensity": ((I + B) * 0.5, (M + D) * 0.5),
        "direction": ((D + B) * 0.5, (M + I) * 0.5),
        "contrast": (I, D),
        "all": (B, M),
        "I/M": (I, M),
        "D/M": (D, M),
        "B/I": (B, I),
        "B/D": (B, D),
        "interaction": (D + I, B + M),
    }
    result = {
        "n": int(len(y)),
        "events": int(y.sum()),
        "means": {k: float(v.mean()) for k, v in loss.items()},
    }
    for subset, mask in [("all", None), ("high", ix.high), ("quiet", ~ix.high)]:
        d = {}
        for k, (x, z) in pairs.items():
            if subset != "all" and k not in (*MAIN, "all"):
                continue
            row = ix.paired(x, z, mask=mask)
            b = row["blocks"]["168"]
            d[k] = dict(
                n=row["n"],
                diff=row["absolute"],
                ci=b["absolute"],
                p=b["p"],
                wins=row["wins"],
                assets=row["assets"],
            )
        assert abs(d["intensity"]["diff"] + d["direction"]["diff"] - d["all"]["diff"]) < 1e-12
        assert abs(d["intensity"]["diff"] - d["direction"]["diff"] - d["contrast"]["diff"]) < 1e-12
        result[subset] = d
    return result


def run(pack=False):
    groups = {}
    for g in GROUPS:
        groups[g] = score(g, pack)
        print(g, groups[g]["n"])
        for k, d in groups[g]["all"].items():
            print(f" {k:12} {1e5 * d['diff']:+.2f} [{d['ci'][0] * 1e5:+.2f}, {d['ci'][1] * 1e5:+.2f}]")
    ps = [max(d["all"][key]["p"] for d in groups.values()) for key in MAIN]
    joint = {}
    for k, p, q in zip(MAIN, ps, holm(ps)):
        lows, highs = zip(*(d["all"][k]["ci"] for d in groups.values()))
        joint[k] = dict(
            p=p, holm=q, positive=q < 0.05 and min(lows) > 0, negative=q < 0.05 and max(highs) < 0
        )
    print(joint)
    return dict(groups=groups, joint=joint)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pack", action="store_true")
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    d = run(a.pack)
    if a.save:
        (HERE / "report.json").write_text(
            json.dumps(d, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
