"""Daily calibration then convex stacking. Compare only the four recorded contrasts."""

import argparse
import csv
import gzip
import os
from pathlib import Path
import sys

for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[3]) / _sub)) if (Path(HERE.parents[3]) / _sub).is_dir() else None
import numpy as np
from prior.classic.read import calibrated, compare
from prior.stack.read import WITHOUT, sequential, stamp
from proof.read import Calendar, holm, load

GROUPS = ("cohort", "early")
TAIL = ("LRW", "LRS", "LRR")
MAIN = (("cheap+LRW", "cheap"), ("without+LRW", "without"),
        ("cheap+LRW", "cheap+LRS"), ("cheap+LRW", "cheap+LRR"))
EXTRA = (("without+LRW", "without+LRS"), ("without+LRW", "without+LRR"))


def panel(group):
    meta, z = load(group)
    with np.load(HERE / (group + ".npz")) as v:
        assert v["assets"].tolist() == meta["assets"] and v["months"].tolist() == meta["months"]
        assert all(np.array_equal(v[k], z[k]) for k in ("t", "asset"))
        assert np.array_equal(v["event"], z["y"] > 1)
        data = dict(X=z["p__raw"], BASE=z["p__base"], ratio=z["p__ratio"], T=z["p__word"],
                    HAR=v["har"], LR=v["logit"], LRW=v["last"], LRS=v["shape"], LRR=v["ratio"])
    return meta, z, {k:v.astype(float) for k, v in data.items()}


def combine(group, z, local):
    """Use the original solver. Its LRW slot holds the chosen last-code reader.

    T is supplied solely for compatibility. Every retained solution excludes it.
    """
    out, ledger, weights = {}, [], {}
    for arm in TAIL:
        pred, w, rows = sequential(z, dict(local, LRW=local[arm]))
        keep = {}
        for base in ("cheap", "without"):
            if arm == "LRW":
                keep[base] = base
            else:
                assert np.array_equal(out[base], pred[base])
            keep[base + "+LRW"] = base + "+" + arm
        for key, name in keep.items():
            assert (w[key][:, -1] == 0).all()
            out[name] = pred[key]
            weights[name] = dict(zip((*WITHOUT, arm), w[key].mean(axis=0)[:-1]))
        for r in rows:
            if r["model"] not in keep:
                continue
            code_weight = r.pop("LRW")
            r.pop("T")
            r["model"] = keep[r["model"]]
            ledger.append(dict(group=group, **r, **{k:code_weight if k == arm else 0 for k in TAIL}))
    return out, weights, ledger


def one(meta, z, local, out, ledger, at, asset):
    t = int(np.datetime64(at.removesuffix("Z"), "s").astype("i8"))
    rows = [r for r in ledger if r["date"] == stamp(t)[:10]]
    ix = [i for i in np.flatnonzero(z["t"] == t)
          if not asset or meta["assets"][z["asset"][i]] == asset]
    if not ix:
        raise ValueError("该市场和时点没有已结算记录")
    print("settled", rows[0]["settled"], "latest maturity UTC", rows[0]["latest_maturity"])
    for r in rows:
        print(r["model"], *(f"{k}={r[k]:.6f}" for k in (*WITHOUT, *TAIL) if r[k]))
    fields = {k:local[k] for k in (*WITHOUT, *TAIL)}
    fields.update(out)
    print("market", *fields, "actual/gate")
    for i in ix:
        print(meta["assets"][z["asset"][i]], *(f"{v[i]:.7f}" for v in fields.values()),
              f'{z["y"][i]:.5f}')


def evaluate(group, at=None, asset=None):
    meta, z, raw = panel(group)
    local = calibrated(meta, z, raw)
    out, weights, ledger = combine(group, z, local)
    if at:
        return one(meta, z, local, out, ledger, at, asset)
    models, pairs = [], []
    y = z["y"] > 1
    clock = Calendar(meta, z, 168)
    for k, v in out.items():
        alarm = v >= .2
        models.append(dict(group=group, model=k, n=len(y), observed=y.mean(), mean_p=v.mean(),
                           brier=np.square(v-y).mean(), checks=int(alarm.sum()),
                           hits=int((alarm & y).sum()), false=int((alarm & ~y).sum()),
                           **{j:weights[k].get(j, 0.) for j in (*WITHOUT, *TAIL)}))
    for a, b in (*MAIN, *EXTRA):
        stats = compare(clock, y, out[a], out[b])
        pairs.append(dict(group=group, candidate=a, reference=b, main=(a,b) in MAIN, **stats))
        print(f'{group} {a}/{b} {stats["reduction"]:+.4f}% '
              f'[{stats["lo"]:+.4f}, {stats["hi"]:+.4f}] net={stats["net"]:+}', flush=True)
        if (a, b) == MAIN[0]:
            for title, applied in (("first new hit", (out[a] >= .2) & (out[b] < .2)),
                                   ("first lost hit", (out[b] >= .2) & (out[a] < .2))):
                ix = np.flatnonzero(applied & y)
                if len(ix):
                    i = ix[0]
                    print(title, stamp(z["t"][i]), meta["assets"][z["asset"][i]],
                          out[b][i], out[a][i], float(z["y"][i]))
    return models, pairs, ledger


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
    with opener(HERE / name, "wt", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", nargs="?", choices=GROUPS)
    p.add_argument("--at", help="one UTC hour, e.g. 2025-11-14T12:00")
    p.add_argument("--asset")
    p.add_argument("--emit", action="store_true")
    args = p.parse_args()
    if args.at and not args.group:
        p.error("choose a group for --at")
    if args.emit and args.group:
        p.error("--emit requires both groups")
    models, pairs, ledger = [], [], []
    for group in ([args.group] if args.group else GROUPS):
        result = evaluate(group, args.at, args.asset)
        if args.at:
            return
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


if __name__ == "__main__":
    main()
