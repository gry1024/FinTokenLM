"""Recalculate the new sample tests from binary words and counts. NumPy only."""

from __future__ import annotations
from pathlib import Path
import argparse
import csv
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
from meaning.read import losses, STEPS, FAMILIES, REG
from proof.read import Calendar, holm

DATA = HERE / "results"
GROUPS = ("late", "first")
MAIN = (
    ("W/S", "all"),
    ("W/C", "all"),
    ("V/W", "all"),
    ("V/C", "all"),
    ("V/C", "no_jump"),
    ("V/D", "all"),
)
EXTRA = (("W/C", "60"), ("W/C", "60_no_jump"), ("W/D", "60"), ("V/C", "60"))
PAIRS = (
    "W/S",
    "W/C",
    "W/H",
    "W/mean",
    "V/W",
    "V/C",
    "V/D",
    "V/S",
    "B/W",
    "F/B",
    "V/F",
    "W/D",
    "V/mean",
    "V/H",
)
TAGS = {"all": (slice(None), slice(None)), "no_jump": (slice(None), slice(4))}
TAGS.update({str(n): (slice(j, j + 1), slice(None)) for j, n in enumerate(STEPS)})
TAGS.update({str(n) + "_no_jump": (slice(j, j + 1), slice(4)) for j, n in enumerate(STEPS)})
TAGS.update({f: (slice(None), slice(j, j + 1)) for j, f in enumerate(FAMILIES)})
TAGS.update({"60_" + f: (slice(2, 3), slice(j, j + 1)) for j, f in enumerate(FAMILIES)})


def solve(count, cross):
    # Sum of n*residual^2, unpenalised global intercept and one effect per code.
    scores = (count + REG).astype("d")
    bias = (cross / scores[:, None]).sum(0) / (count / scores).sum()
    return np.rint(10000 * (cross + REG * bias) / scores[:, None]) / 10000


def tables(m):
    with np.load(DATA / "fit" / (m + ".npz")) as fit:
        arms = fit["fields"].tolist()
        count, positive = fit["n"], fit["cross"]
        assert (count.sum(1) == count[0].sum()).all()
        assert (positive.sum(1) == positive[0].sum(0)).all()
        lookups = {k: solve(n, p) for k, n, p in zip(arms, count, positive)}
        lookups["mean"] = np.rint(10000 * positive[0].sum(0) / count[0].sum()) / 10000
        return lookups


def read(g):
    with np.load(DATA / (g + ".npz")) as raw:
        z = dict(raw)
    m = z["t"].astype("datetime64[s]").astype("datetime64[M]")
    names = z["assets"].tolist()
    n = len(z["t"])
    totals = np.bincount(z["asset"], minlength=len(names))
    clock = dict(
        n=n, hours=len(np.unique(z["t"])), months=np.unique(m).astype("U").tolist(), assets=names
    )
    assert (np.diff(z["t"].astype("i8") * 32 + z["asset"]) > 0).all()
    answer = np.unpackbits(z["labels"], axis=1, count=66)
    cols = z["arms"].tolist()
    ix = {k: z["codes"][:, j] for j, k in enumerate(cols)}
    parts = {k: np.empty((n, 3, 5), dtype="f") for k in [*cols, "mean"]}
    event = {k: np.zeros(66) for k in parts}
    for month in clock["months"]:
        use = m == np.datetime64(month)
        tab = tables(month)
        for k in event:
            p = tab[k][ix[k][use]] if k in ix else tab[k]
            parts[k][use] = losses(p, answer[use])
            event[k] += np.sum((p - answer[use]) ** 2, axis=0)
    panel = evaluation(clock, z, parts, event, PAIRS, answer)
    panel["continuous"] = {k: float(v.mean(dtype="d")) for k, v in zip(("W", "V"), z["teachers"].T)}
    panel["by_asset"] = dict(zip(names, totals.tolist()))
    return panel


def evaluation(clock, z, parts, event, comparisons, answer):
    paired = Calendar(clock, z, 168)
    pairs = {}
    for status, (h, u) in TAGS.items():
        pooled = {k: v[:, h, u].mean((1, 2), dtype="d") for k, v in parts.items()}
        for case in comparisons:
            if status not in ("all", "5", "15", "60", "60_no_jump", "no_jump") and case not in (
                "W/C",
                "V/C",
                "V/W",
                "W/S",
                "W/D",
            ):
                continue
            a, b = case.split("/")
            r = paired.paired(pooled[a], pooled[b])
            d = r.pop("blocks")["168"]
            pairs.setdefault(case, {})[status] = {**r, "ci": d["percent"], "p": d["p"]}
    means = {
        k: dict(
            average=x.mean(dtype="d"),
            grid=x.mean(0, dtype="d").tolist(),
            by_event=(event[k] / len(answer)).tolist(),
        )
        for k, x in parts.items()
    }
    print(clock["n"], clock["months"][0], clock["months"][-1], flush=True)
    for k in comparisons:
        vals = pairs[k]
        print(
            "  ",
            k,
            "all/5/15/60/60_no_jump",
            np.round([vals[tag]["percent"] for tag in ("all", "5", "15", "60", "60_no_jump")], 4),
            flush=True,
        )
    return dict(**clock, pairs=pairs, metrics=means, events=answer.sum(0).tolist())


def joint(panels):
    ns = MAIN + EXTRA
    ps = [max(d["pairs"][k][t]["p"] for d in panels.values()) for k, t in ns]
    separate = holm(ps[: len(MAIN)]) + holm(ps[len(MAIN) :])
    combined = holm(ps)
    out = {}
    for j, (k, t) in enumerate(ns):
        pos = all(d["pairs"][k][t]["ci"][0] > 0 for d in panels.values())
        neg = all(d["pairs"][k][t]["ci"][1] < 0 for d in panels.values())
        out[k + ":" + t] = dict(
            p=ps[j],
            family=separate[j],
            holm=combined[j],
            positive=pos and combined[j] < 0.05,
            negative=neg and combined[j] < 0.05,
        )
    return out


def publish(dest, doc):
    dest.with_suffix(".json").write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n")
    with dest.with_suffix(".csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "panel",
                "pair",
                "task",
                "n",
                "left",
                "right",
                "gain_pct",
                "lo",
                "hi",
                "p",
                "holm",
                "wins",
                "markets",
                "months_won",
                "months",
            ]
        )
        for g, d in doc["panels"].items():
            for k, v in d["pairs"].items():
                for tag, r in v.items():
                    adj = doc.get("joint", {}).get(k + ":" + tag, {}).get("holm", "")
                    w.writerow(
                        [
                            g,
                            k,
                            tag,
                            r["n"],
                            r["model"],
                            r["reference"],
                            r["percent"],
                            *r["ci"],
                            r["p"],
                            adj,
                            r["wins"],
                            r["assets"],
                            sum(x > 0 for x in r["monthly"]),
                            len(r["monthly"]),
                        ]
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    panels = {g: read(g) for g in GROUPS}
    tests = joint(panels)
    print(json.dumps(tests, indent=1))
    if args.save:
        publish(DATA / "report", dict(panels=panels, joint=tests))
