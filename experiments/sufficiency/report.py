"""Recompute paired month-block uncertainty from compact market-month totals."""

from __future__ import annotations
from itertools import product
import json
from pathlib import Path
import argparse
import numpy as np

from spec import ALL, ARMS, MODELS, CHANNELS

ROOT = Path(__file__).resolve().parents[2]
PRIMARY = ["coverage_path", "coverage_pressure", "KV", "soft_old"]
GROUPS = ["client", "cohort", "early"]


def compact(x):
    if isinstance(x, dict):
        return {k: compact(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        x = x.tolist()
    if isinstance(x, (list, tuple)):
        return [compact(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 11)
    return x


def summarize(group):
    with np.load(ROOT / f"{group}.npz") as z:
        d = dict(z)
    months, month = np.unique(d["m"], return_inverse=True)
    coins, asset = np.unique(d["s"], return_inverse=True)
    t = np.eye(len(months))[month].T
    c = np.eye(len(coins))[asset].T
    n = d["n"]
    nt = t @ n
    na = c @ n
    N = n.sum()
    rng = np.random.default_rng(24061)
    k = len(months)
    first = rng.integers(0, k, size=(10000, k // 2))
    weights = np.eye(k)[np.column_stack([first, (first + 1) % k])].sum(1)
    signs = np.asarray(list(product([-1, 1], repeat=k)))
    denom = weights @ nt

    def effect(raw, detail=False):
        m = t @ raw
        x = raw.sum()
        draws = (weights @ m) / denom
        info = dict(value=float(x / N), ci=np.quantile(draws, [0.025, 0.975]))
        if detail:
            a = c @ raw
            no_m = (x - m) / (N - nt)
            no_a = (x - a) / (N - na)
            info.update(
                months=int((m > 0).sum()),
                markets=int((a > 0).sum()),
                withoutMonth=[no_m.min(), no_m.max()],
                withoutAsset=[no_a.min(), no_a.max()],
                monthValues=m / nt,
                p=float(np.mean(signs @ m >= x - 1.0e-12)),
            )
        return info

    def column(field, k):
        names = MODELS if field == "bits" else ALL
        return d[field][:, names.index(k)]

    arms = {}
    for j, k in enumerate(ALL):
        vals = {
            key: d[key][:, j].sum() / N
            for key in ["pred", "brier", "correction", "absolute", "squared", "displaced"]
        }
        vals["difference"] = effect(column("difference", k), k in PRIMARY)
        if k in ARMS:
            vals["distance"] = effect(column("dist", k))
            vals["hit"] = effect(column("exact", k))
        if k in MODELS:
            vals["bits"] = effect(column("bits", k))
        arms[k] = vals
    contributions = {}
    for i, k in enumerate(CHANNELS):
        contributions[k] = {
            f: effect(d[f + "_phi"][:, i]) for f in ["dist", "hit", "brier", "absolute"]
        }
    extra = dict(
        coverage_path=effect(d["dist_phi"][:, 0] - d["dist_phi"][:, 1], True),
        coverage_pressure=effect(d["dist_phi"][:, 0] - d["dist_phi"][:, 2], True),
    )
    for k in ["KV", "soft_old"]:
        extra[k] = arms[k]["difference"]
    facts = arms["AJF"]
    print(group, "n", N, "truth", round(facts["brier"], 6))
    for k, row in arms.items():
        print(
            "%-12s  hit%7.2f D%8.4f |p|%8.4f Brier gain%9.2f [%8.2f,%8.2f]"
            % (
                k,
                row.get("hit", {"value": 0})["value"] * 100,
                row.get("distance", {"value": 0})["value"],
                row["absolute"] * 100,
                row["difference"]["value"] * 1e6,
                *(row["difference"]["ci"] * 1e6),
            )
        )
    print("Shapley", compact(contributions))
    for k, v in extra.items():
        print(k, v["value"], v["ci"], v["p"])
    return dict(
        n=int(N),
        markets=coins.tolist(),
        months=months.tolist(),
        monthlyN=nt.astype(int),
        actual=int(d["event"].sum()),
        maxError=float(d["max_delta"]),
        arms=arms,
        contributions=contributions,
        primary=extra,
    )


def holm(items):
    p = np.array([a["p"] for a in items])
    order = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    for ix, val in zip(order, adj):
        items[ix]["holm"] = val


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--development", action="store_true")
    groups = ["client"] if a.parse_args().development else GROUPS
    rows = {g: summarize(g) for g in groups}
    if len(groups) == 3:
        holm([rows[g]["primary"][k] for g in groups[1:] for k in PRIMARY])
        (ROOT / "summary.json").write_text(
            json.dumps(compact(rows), separators=(",", ":")) + "\n"
        )
        examples = {g: json.loads((ROOT / f"{g}_cases.json").read_text()) for g in groups}
        (ROOT / "examples.json").write_text(json.dumps(examples, separators=(",", ":")) + "\n")
