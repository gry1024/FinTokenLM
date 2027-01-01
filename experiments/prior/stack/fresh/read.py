"""Replicate five locked tests from included hourly probabilities. Requires NumPy and SciPy."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import os
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
import numpy as np
from prior.classic.read import compare, calibrated
from prior.stack.read import LAG, WITHOUT, sufficient, simplex, stamp
from prior.stack.next.read import MAIN as FIRST_FOUR, EXTRA as FIRST_TWO
from proof.read import Calendar, holm

GROUPS = ("late", "first")
TAIL = ("LRW", "LRS", "LRR", "LRC")
MAIN = (*FIRST_FOUR, ("cheap+LRW", "cheap+LRC"))
EXTRA = (*FIRST_TWO, ("without+LRW", "without+LRC"))
NAMES = (*WITHOUT, *TAIL)
PROB = ("p__raw", "har", "logit", "p__base", "p__ratio", "last", "shape", "ratio", "hand")


def panel(group):
    records = ROOT / "experiments/meaning/revision/records"
    for g in GROUPS:
        if not (records / (g+"-coverage.json")).exists():
            raise FileNotFoundError(f"{g} coverage missing")
    manifest = json.loads((records / (group+".json")).read_text())
    with np.load(HERE / (group+".npz")) as f:
        z = {k:f[k] for k in ("t", "asset", "y", "previous", "id_last", "id_shape",
                              "id_ratio", "id_hand")}
        p = {k:f[src].astype(float) for k, src in zip(NAMES, PROB)}
        names, months = f["assets"].tolist(), f["months"].tolist()
    assert names == manifest["assets"]
    assert (np.diff(z["t"].astype("i8")*256 + z["asset"]) > 0).all()
    assert all(np.isfinite(v).all() for v in [*z.values(), *p.values()])
    hours = len(np.unique(z["t"]))
    return dict(assets=names, months=months, hours=hours, n=len(z["t"])), z, p


def combine(group, z, p):
    """Same solver as next. Omit T, which had zero weight by design in every comparison."""
    out, weights, log = {}, {}, []
    t = z["t"].astype("i8")
    y = z["y"] > 1
    for tail in TAIL:
        x = np.column_stack([p[name] for name in (*WITHOUT, tail)])
        days, which, matured, h, rhs = sufficient(t, y, x)
        w = simplex(h, rhs, matured)
        keep = {"cheap+LRW":"cheap+"+tail, "without+LRW":"without+"+tail}
        if tail == "LRW":
            keep.update(cheap="cheap", without="without")
        for key, name in keep.items():
            v = w[key]
            out[name] = np.einsum("ij,ij->i", x, v[which])
            weights[name] = dict(zip((*WITHOUT, tail), v.mean(axis=0)))
            for date, n, coeff in zip(days, matured, v):
                latest = t[n-1] + LAG if n else None
                assert not n or latest <= date
                entry = dict.fromkeys(NAMES, 0.)
                entry.update(zip((*WITHOUT, tail), coeff))
                log.append(dict(group=group, date=stamp(date)[:10], model=name, settled=int(n),
                                latest_maturity=stamp(latest) if n else "", **entry))
    return out, weights, log


def inspect(meta, z, p, out, log, at, asset):
    t = int(np.datetime64(at.removesuffix("Z"), "s").astype("i8"))
    ix = [i for i in np.flatnonzero(z["t"] == t)
          if not asset or meta["assets"][z["asset"][i]] == asset]
    if not ix:
        raise ValueError("市场或时刻不在已结算样本内")
    rows = [r for r in log if r["date"] == stamp(t)[:10]]
    print("settled", rows[0]["settled"], "latest maturity UTC", rows[0]["latest_maturity"])
    for row in rows:
        print(row["model"], *(f"{k}={row[k]:.6f}" for k in NAMES if row[k]))
    print("market W S R C", *p, *out, "actual/gate")
    for i in ix:
        print(meta["assets"][z["asset"][i]], *(z[k][i] for k in z if k.startswith("id_")),
              *(f"{v[i]:.7f}" for v in (*p.values(), *out.values())), f'{z["y"][i]:.6f}')


def evaluate(group, at=None, asset=None):
    meta, z, raw = panel(group)
    p = calibrated(meta, z, raw)
    out, weights, log = combine(group, z, p)
    if at:
        return inspect(meta, z, p, out, log, at, asset)
    y = z["y"] > 1
    clock = Calendar(meta, z, 168)
    models, pairs = [], []
    for k, v in out.items():
        alarm = v >= .2
        models.append(dict(group=group, model=k, n=len(y), observed=y.mean(), mean_p=v.mean(),
                           brier=np.square(v-y).mean(), checks=int(alarm.sum()),
                           hits=int((alarm & y).sum()), false=int((alarm & ~y).sum()),
                           **{j:weights[k].get(j, 0.) for j in NAMES}))
    for a, b in (*MAIN, *EXTRA):
        stats = compare(clock, y, out[a], out[b])
        pairs.append(dict(group=group, candidate=a, reference=b, main=(a,b) in MAIN, **stats))
        print(f'{group} {a}/{b} {stats["reduction"]:+.4f}% '
              f'[{stats["lo"]:+.4f}, {stats["hi"]:+.4f}] net={stats["net"]:+}', flush=True)
    for kind, a, b in [("first new hit", *MAIN[0]), ("first lost hit", *MAIN[0][::-1])]:
        ix = np.flatnonzero(y & (out[a] >= .2) & (out[b] < .2))
        if len(ix):
            i = ix[0]
            print(kind, stamp(z["t"][i]), meta["assets"][z["asset"][i]], "W", z["id_last"][i],
                  "cheap", out["cheap"][i], "cheap+LRW", out["cheap+LRW"][i],
                  "actual/gate", z["y"][i])
    return models, pairs, log


def adjust(pairs):
    out = []
    for a, b in MAIN:
        rows = [r for r in pairs if r["candidate"] == a and r["reference"] == b]
        assert [r["group"] for r in rows] == list(GROUPS)
        out.append(dict(candidate=a, reference=b, max_p=max(r["p"] for r in rows),
                        min_ci=min(r["lo"] for r in rows)))
    for r, q in zip(out, holm([r["max_p"] for r in out])):
        r.update(holm=q, passed=bool(q < .05 and r["min_ci"] > 0))
    return out


def save(name, rows):
    opener = gzip.open if name.endswith(".gz") else open
    with opener(HERE / name, "wt", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", choices=GROUPS)
    parser.add_argument("--at", help="one UTC hour")
    parser.add_argument("--asset")
    parser.add_argument("--emit", action="store_true")
    args = parser.parse_args()
    if args.at and not args.group:
        parser.error("choose one group for --at")
    if args.group and args.emit:
        parser.error("--emit requires both groups")
    models, pairs, ledger = [], [], []
    for g in [args.group] if args.group else GROUPS:
        result = evaluate(g, args.at, args.asset)
        if args.at:
            sys.exit(0)
        for table, rows in zip((models, pairs, ledger), result):
            table.extend(rows)
    if not args.group:
        decisions = adjust(pairs)
        print(decisions)
    if args.emit:
        save("models.csv", models)
        save("pairs.csv", pairs)
        save("adjusted.csv", decisions)
        save("weights.csv.gz", ledger)
