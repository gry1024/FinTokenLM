"""Daily convex combinations using only previously issued, already settled predictions."""

import argparse
import csv
import gzip
from itertools import combinations
import os
from pathlib import Path
import sys

for env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[env] = "1"
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
import numpy as np
from prior.classic.read import GROUPS, panel, calibrated, compare
from proof.read import Calendar, holm

DAY, LAG = 86400, 3900
CHEAP = ("X", "HAR", "LR")
WITHOUT = (*CHEAP, "BASE", "ratio")
NAMES = (*WITHOUT, "LRW", "T")
STACKS = {
    "cheap": CHEAP,
    "cheap+T": (*CHEAP, "T"),
    "cheap+BASE": (*CHEAP, "BASE"),
    "cheap+ratio": (*CHEAP, "ratio"),
    "cheap+LRW": (*CHEAP, "LRW"),
    "cheap+LRW+T": (*CHEAP, "LRW", "T"),
    "without": WITHOUT,
    "without+T": (*WITHOUT, "T"),
    "without+LRW": (*WITHOUT, "LRW"),
    "full": NAMES,
}
MAIN = (("cheap+T", "cheap"), ("cheap+T", "cheap+BASE"), ("cheap+T", "cheap+ratio"),
        ("full", "without"))
EXTRA = (("cheap+LRW", "cheap"), ("cheap+T", "cheap+LRW"), ("cheap+LRW+T", "cheap+LRW"),
         ("without+T", "without"), ("without+LRW", "without"), ("full", "without+LRW"),
         ("full", "without+T"), ("cheap", "X"), ("cheap", "fixedH"), ("cheap+T", "fixedT"),
         ("cheap+T", "X"), ("cheap+ratio", "cheap"), ("without", "cheap"))


def stamp(t):
    return str(np.datetime64(int(t), "s"))[:16]


def sufficient(t, y, p):
    """Fit w over alternatives to X, so weight_X = 1 - sum(w).

    Apart from X's constant loss, the objective is w'Aw - 2 w'b.
    Adding the all-ones matrix charges (1 - weight_X)^2 only once.
    """
    days, index = np.unique(t // DAY * DAY, return_inverse=True)
    matured = np.searchsorted(t + LAG, days, side="right")
    k = p.shape[1] - 1
    h = np.ones((len(days), k, k))
    rhs = np.zeros((len(days), k))
    old = 0
    for i, stop in enumerate(matured):
        prev = p[old:stop]
        delta = prev[:, 1:] - prev[:, [0]]
        h[i] = h[i - 1] + delta.T @ delta
        rhs[i] = rhs[i - 1] + delta.T @ (y[old:stop] - prev[:, 0])
        old = stop
    return days, index, matured, h, rhs


def simplex(h, rhs, matured):
    """Exact low-dimensional QP by enumerating nonzero supports, batched across days.

    A solution on a face either leaves some weight for X, or uses the entire
    budget. Negative candidates are covered by a smaller support.
    """
    n, k = rhs.shape
    default = np.zeros((n, k + 1))
    default[:, 0] = 1.
    best = {name: default.copy() for name in STACKS}
    value = {name: np.zeros(n) for name in STACKS}
    ready = np.flatnonzero(matured)
    for count in range(1, k + 1):
        for face in combinations(range(k), count):
            cols = np.array(face)
            a = h[ready][:, cols][:, :, cols]
            b = rhs[ready][:, cols]
            solved = np.linalg.solve(a, np.stack([b, np.ones_like(b)], axis=-1))
            point, normal = solved[..., 0], solved[..., 1]
            extra = np.maximum(0, point.sum(1) - 1)
            u = point - normal * (extra / normal.sum(1))[:, None]
            score = np.einsum("ij,ijk,ik->i", u, a, u) - 2 * np.sum(u * b, axis=1)
            score[np.any(u < 0, axis=1)] = np.inf
            named = {NAMES[j + 1] for j in cols}
            for name, allowed in STACKS.items():
                if not named.issubset(allowed):
                    continue
                take = score < value[name][ready]
                days = ready[take]
                value[name][days] = score[take]
                best[name][days] = 0.
                best[name][np.ix_(days, cols + 1)] = u[take]
                best[name][days, 0] = np.maximum(1 - u[take].sum(1), 0.)
    return best


def sequential(z, p):
    t = z["t"].astype("i8")
    x = np.column_stack([p[k] for k in NAMES])
    days, day_index, matured, h, rhs = sufficient(t, z["y"] > 1, x)
    weights = simplex(h, rhs, matured)
    forecasts = {k: np.einsum("ij,ij->i", x, w[day_index]) for k, w in weights.items()}
    forecasts.update(X=p["X"], fixedT=.75 * p["X"] + .25 * p["T"],
                     fixedH=.75 * p["X"] + .25 * p["HAR"])
    ledger = []
    for i, (date, n) in enumerate(zip(days, matured)):
        for name, w in weights.items():
            ledger.append(dict(date=stamp(date)[:10], model=name, settled=int(n),
                               latest_maturity=stamp(t[n - 1] + LAG) if n else "",
                               **dict(zip(NAMES, w[i]))))
    return forecasts, weights, ledger


def decide(meta, z, p, t, asset):
    stamp_s = int(np.datetime64(t.removesuffix("Z"), "s").astype("i8"))
    select = np.flatnonzero(z["t"] == stamp_s)
    scores, weights, log = sequential(z, p)
    today = [v for v in log if v["date"] == stamp(stamp_s)[:10]]
    if not len(select):
        raise ValueError("选择一个已经结算的 UTC 整点")
    print("trained on", today[0]["settled"], "latest maturity", today[0]["latest_maturity"])
    for row in today:
        print(row["model"], " ".join(f'{k}={row[k]:.4f}' for k in NAMES if row[k]))
    fields = {**p, **scores}
    print("market", *fields, "actual/gate")
    for i in select:
        name = meta["assets"][z["asset"][i]]
        if not asset or asset == name:
            print(name, *(f'{v[i]:.6f}' for v in fields.values()), f'{z["y"][i]:.5f}')


def evaluate(group, raw_only, at, asset):
    meta, z, data = panel(group)
    data["ratio"] = z["p__ratio"].astype(float)
    inputs = {k: data[k] for k in NAMES}
    if at:
        return decide(meta, z, inputs, at, asset)
    y = z["y"] > 1
    calendar = Calendar(meta, z, 168)
    models, results, ledger = [], [], []
    for stage in (["raw"] if raw_only else ["raw", "online"]):
        p = inputs if stage == "raw" else calibrated(meta, z, inputs)
        predictions, weights, log = sequential(z, p)
        meta_row = dict(group=group, stage=stage)
        ledger.extend({**meta_row, **v} for v in log)
        for k, pred in predictions.items():
            alarm = pred >= .2
            entry = dict(**meta_row, model=k, n=len(y), observed=y.mean(), mean_p=pred.mean(),
                         brier=np.square(pred-y).mean(), checks=int(alarm.sum()),
                         hits=int((alarm & y).sum()), false=int((alarm & ~y).sum()))
            if k in weights:
                entry.update(zip(NAMES, weights[k].mean(0)))
            models.append(entry)
        for a, b in (*MAIN, *EXTRA):
            stats = compare(calendar, y, predictions[a], predictions[b])
            results.append(dict(**meta_row, candidate=a, reference=b, **stats))
            if (a, b) in MAIN:
                print(f'{group} {stage} {a}/{b} {stats["reduction"]:+.4f}% '
                      f'[{stats["lo"]:+.4f}, {stats["hi"]:+.4f}] '
                      f'net={stats["net"]:+}', flush=True)
    return models, results, ledger


def adjust(results):
    out = []
    for a, b in MAIN:
        values = [r for r in results if r["stage"] == "raw"
                  and r["candidate"] == a and r["reference"] == b]
        out.append(dict(candidate=a, reference=b, max_p=max(r["p"] for r in values),
                        min_ci=min(r["lo"] for r in values)))
    for row, q in zip(out, holm([r["max_p"] for r in out])):
        row.update(holm=q, passed=bool(q < .05 and row["min_ci"] > 0))
    return out


def write(file, rows):
    opener = gzip.open if file.endswith(".gz") else open
    with opener(HERE / file, "wt", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", choices=GROUPS)
    parser.add_argument("--raw-only", action="store_true")
    parser.add_argument("--emit", action="store_true")
    parser.add_argument("--at", help="show one raw forecast, e.g. 2025-08-05T12:00")
    parser.add_argument("--asset")
    args = parser.parse_args()
    if args.at and not args.group:
        parser.error("choose a group for --at")
    if args.emit and (args.group or args.raw_only):
        parser.error("--emit requires both groups and stages")
    models, results, ledger = [], [], []
    for g in [args.group] if args.group else GROUPS:
        saved = evaluate(g, args.raw_only, args.at, args.asset)
        if args.at:
            return
        for target, rows in zip((models, results, ledger), saved):
            target.extend(rows)
    if not args.group:
        adj = adjust(results)
        print(adj)
    if args.emit:
        write("models.csv", models)
        write("pairs.csv", results)
        write("weights.csv.gz", ledger)
        write("adjusted.csv", adj)


if __name__ == "__main__":
    main()
