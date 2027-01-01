"""Held-out retention decisions. One 10-test family, two panels and three components."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from rate.data import ROOT, load, paths, periods
from rate.evaluate import write
from rate.replay import replay
from rate.study import AXES

GROUPS = ("client", "cohort", "early")
FIXED = ("P5", "S22", "P4", "F44")
AUDIT = ("none", "C", "P3", "S22", "P4", "P5", "F44", "S55", "W", "T")


def read(group, name):
    with open(ROOT / group / (name + ".csv")) as f:
        return list(csv.DictReader(f))


def holm(p):
    """Holm correction across all comparisons; no independence assumption."""
    z = np.asarray(p)
    i = np.argsort(z)
    out = np.empty(len(i))
    out[i] = np.maximum.accumulate((len(i) - np.arange(len(i))) * z[i]).clip(0.0, 1.0)
    return out


def decisions(block):
    rows = []
    for g in GROUPS[1:]:
        target = {r["method"]: r for r in read(g, "bounds") if r["block"] == str(block)}
        scores = {r["name"]: r for r in read(g, "scores")}
        for key, control in [(k, "C") for k in FIXED] + [("S22", "P5")]:
            t = target[key]
            cols = {k: float(t[control + "_" + k + "_margin"]) for k in AXES}
            row = dict(
                group=g,
                method=key,
                baseline=control,
                block=block,
                **cols,
                reference_positive=all(float(target[control][j]) > 0 for j in AXES[:2]),
                p=float(t[control + "_p"]),
                wire=int(scores[key]["wire"]),
                shared=int(scores[key]["shared"]),
                fewer_bytes=int(scores[key]["shared"]) < int(scores[control]["shared"]),
            )
            for k in AXES:
                for suffix in ("lower", "sim", "p", "diff", "lo", "hi"):
                    row[k + "_" + suffix] = float(t[control + "_" + k + "_" + suffix])
            rows.append(row)
    for item, corrected in zip(rows, holm([r["p"] for r in rows])):
        item["holm"] = corrected
        item["pass"] = bool(
            item["reference_positive"] and corrected < 0.05 and min(item[k] for k in AXES) > 0
        )
    return rows


def health(g):
    monthly = []
    asset = {}
    truth = []
    old = set()
    for m in periods("client"):
        with np.load(paths("client", m)[1] / "evaluation.npz") as z:
            old.update(z["assets"].tolist())
    touched = set()
    for m in periods(g):
        _, folder = paths(g, m)
        d = load(folder / "evaluation.npz")
        counts = d["valid"].sum(1)
        touched.update(d["assets"].tolist())
        metrics = load(folder / "metrics.npz")
        names = metrics["methods"].tolist()
        err = []
        cols = np.nonzero(d["valid"])[1]
        for k in AUDIT:
            pred = replay(folder, k, d["side"], counts)
            v = (pred - d["y"]) ** 2
            reference = metrics["results"][names.index(k), :, :, 0].sum(0)
            err.append(float(np.abs(reference - v.sum(0)).max()))
            if err[-1] > 1.0e-6:
                raise ArithmeticError((g, m, k, "archive replay"))
            sums = np.stack(
                [np.bincount(cols, v[:, j], minlength=len(d["assets"])) for j in range(2)], 1
            )
            for sym, x in zip(d["assets"], sums):
                entry = asset.setdefault(sym, {u: np.zeros(2) for u in AUDIT})
                entry[k] += x
        monthly.append(
            {
                "group": g,
                "month": m,
                "listed": len(d["assets"]),
                "hours": len(counts),
                "complete": int(d["valid"].sum()),
                "missing": int((~d["valid"]).sum()),
                "low": int(counts.min()),
                "high": int(counts.max()),
                "overlap_assets": len(touched & old),
                "max_replay_sum_delta": max(err),
            }
        )
    if g != "client" and touched & old:
        raise RuntimeError("repeat the planned non-overlapping sensitivity")
    errors = np.stack([[a[k] for k in AUDIT] for a in asset.values()])
    total = errors.sum(0)
    omit = total[None] - errors
    h = 100 * (1 - omit / omit[:, :1])
    for j, k in enumerate(AUDIT):
        mean = h[:, j].mean(1)
        truth.append(
            {
                "group": g,
                "name": k,
                "omit_asset_low": mean.min(),
                "omit_asset_high": mean.max(),
                "active_assets": int((errors[:, 0].sum(1) > 0).sum()),
            }
        )
    return monthly, truth


def summarize():
    gate = json.loads((ROOT / "rule.json").read_text())
    assert [gate[k]["name"] for k in ("least", "smaller", "wire", "strict")] == [
        "S22",
        "S22",
        "P4",
        "F44",
    ]
    rows = []
    for size in (168, 24, 72, "month"):
        rows += decisions(size)
    write(ROOT / "decisions.csv", rows)
    checks = []
    sensitivities = []
    for g in GROUPS:
        a, b = health(g)
        checks += a
        sensitivities += b
    write(ROOT / "coverage.csv", checks)
    write(ROOT / "omissions.csv", sensitivities)
    for r in rows[:10]:
        print(r["group"], r["method"], r["baseline"], round(r["holm"], 4), r["pass"])


if __name__ == "__main__":
    summarize()
