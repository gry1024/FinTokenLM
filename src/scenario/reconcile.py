"""Reweight saved rollout scenarios from the same forecast, then score.

Array order in the rollout files is market-major. Output order is UTC first
and market second, including holes after a market ceases to be observed.
"""

from __future__ import annotations
import sys, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import CACHE, GATE, save
from engine.codec import predicted_cdf
from language.tape import PATH
from cohort.panel import store, periods
from scenario.weights import assess
from study.stats import write, paired, holm

SEEDS = (47, 131, 509)
ARMS = ("word", "base")


def observed(group, m, arm):
    if group == "client":
        file = CACHE / "evaluation" / m / "client-transformer.npz"
        with np.load(file) as z:
            theta = z["pars__" + arm]
            t, assets = z["t"], z["assets"]
            truth = z["actual"].transpose(1, 0, 2).reshape(-1, 3)
            p = z["p__" + arm].T.ravel()
        with np.load(file.with_name("client-ar.npz")) as u:
            par = u[arm + "_p"].T.ravel()
        path = CACHE / "scenarios" / m
        draws = [np.load(path / f"client-{arm}-{s}.npy", mmap_mode="r") for s in SEEDS]
        col, row = np.where(np.ones((len(assets), len(t))))
    elif group == "blind":
        path = PATH / "runs" / "blind"
        theta = []
        draws = []
        for s in SEEDS:
            with np.load(path / f"{arm}-{s}.npz") as z:
                t, assets = z["t"], z["sym"]
                truth = z["y"]
                theta.append(z["pars"])
            with np.load(PATH / "generated" / f"{arm}-{s}-blind-3600-128.npz") as z:
                if not np.array_equal(z["y"], truth):
                    raise ValueError("hour mismatch")
                draws.append(z["samples"])
        theta = np.stack(theta)
        p = par = None
        col, row = np.where(np.ones((len(assets), len(t))))
    else:
        path = store(group) / m
        with np.load(path / "v1.npz") as z:
            t, assets = z["t"], z["assets"]
            col, row = np.where(np.isfinite(z["y"].T))
            theta = z["params__" + arm][row, col].transpose(1, 0, 2)
            truth = z["actual"][row, col]
            p = z["p__" + arm][row, col]
        with np.load(path / "ar.npz") as z:
            par = z["p__" + arm][row, col]
        draws = [np.load(path / "paths" / f"{arm}-{s}-128.npy", mmap_mode="r") for s in SEEDS]
    law = predicted_cdf(theta)
    n = len(row)
    todo = {}
    for j in range(0, n, 768):
        sl = slice(j, j + 768)
        sample = np.concatenate([v[sl] for v in draws], axis=1)
        for name, r in assess(sample, law[sl], truth[sl]).items():
            todo.setdefault(name, []).append(r)
    scores = {k: np.concatenate(v) for k, v in todo.items()}
    if p is not None:
        if np.max(abs(scores["direct_p"] - p)) > 1e-5 or np.max(abs(scores["ar_p"] - par)) > 1e-5:
            raise ValueError(f"alignment {group} {m} {arm}")

    def view(x):
        v = np.full((len(t), len(assets)), np.nan, dtype="f")
        v[row, col] = x
        return v

    return dict(
        t=t,
        assets=assets,
        y=view(truth[:, 0] / GATE),
        **{k + "__" + arm: view(v) for k, v in scores.items()},
    )


def run(group, m):
    file = store(group) / m / "projection.npz"
    if file.exists():
        return
    batch = {}
    for a in ARMS:
        batch.update(observed(group, m, a))
    save(file, **batch)
    print(group, m, int(np.isfinite(batch["y"]).sum()), flush=True)


def summarize(group):
    months = ["blind"] if group == "blind" else periods(group)
    data = {}
    for j, m in enumerate(months):
        with np.load(store(group) / m / "projection.npz") as z:
            for k in z.files:
                if k != "assets":
                    data.setdefault(k, []).append(z[k])
            data.setdefault("month", []).append(np.full(len(z["t"]), j))
    d = {k: np.concatenate(v) for k, v in data.items()}
    t, mo = d.pop("t"), d.pop("month")
    y = d.pop("y")
    desc = {k: float(np.nanmean(v.astype(float))) for k, v in d.items()}
    out = dict(means=desc, n=int(np.isfinite(y).sum()), pairs={})
    tests = []
    for metric in ("crps", "brier", "tail", "direction"):
        pairs = [
            ("word", "guided", "word", "ar"),
            ("base", "guided", "base", "ar"),
            ("word", "guided", "base", "guided"),
        ]
        if metric != "direction":
            pairs.extend(
                [
                    ("word", "guided", "word", "direct"),
                    ("word", "guided", "word", "blend"),
                    ("word", "projected", "word", "ar"),
                    ("word", "blend", "word", "direct"),
                ]
            )
        for a, x, b, z in pairs:
            u = d[x + "_" + metric + "__" + a]
            v = d[z + "_" + metric + "__" + b]
            key = metric + ":" + a + "." + x + "/" + b + "." + z
            q = out["pairs"][key] = paired(u, v, t)
            if metric == "crps" and a == "word" and x == "guided" and (z == "ar" or b == "base"):
                tests.append(q)
            q["monthly"] = [
                float(100 * (1 - np.nanmean(u[mo == j]) / np.nanmean(v[mo == j])))
                for j in range(len(months))
            ]
            print(key, round(q["percent"], 3), np.round(q["blocks"]["168"]["percent"], 3), flush=True)
    for q, p in zip(tests, holm([v["blocks"]["168"]["p"] for v in tests])):
        q["holm"] = p
    write(store(group) / "projection.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="+", choices=["blind", "client", "cohort", "early"])
    a = p.parse_args()
    for g in a.groups:
        for m in ["blind"] if g == "blind" else periods(g):
            run(g, m)
        summarize(g)
