"""Recompute shelf-life results from bundled codes and calibration counts. NumPy only."""
from pathlib import Path
import argparse
import csv
import os
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
import numpy as np
from meaning.revision.read import DATA, solve
from proof.read import Calendar, holm

GROUPS = ("late", "first")
ARMS = ("W", "V", "C")
LAGS = (1, 3, 6)
FAMILIES = ("amplitude", "count", "body", "flow", "jump")
PRIMARY = [
    ("after", "fixed_W", "fixed_C"), ("after", "fixed_V", "fixed_C"),
    ("after", "fixed_V", "fixed_W"), ("after", "monthly_W", "fixed_W"),
    ("after", "monthly_V", "fixed_V"), ("after", "fixed_W", "monthly_C"),
    ("last", "fixed_W", "fixed_C"), ("last", "fixed_V", "fixed_C"),
]


def periods(group):
    start = {"late": "2025-08", "first": "2024-08"}[group]
    return [str(np.datetime64(start) + j) for j in range(12)]


def archived(group):
    with np.load(DATA / (group + ".npz")) as f:
        z = {k:f[k] for k in ("t", "assets", "asset")}
        z["t"] = z["t"].astype("i8")
        month = z["t"].astype("datetime64[s]").astype("datetime64[M]")
        assert np.unique(month).astype("U").tolist() == periods(group)
        words = f["codes"][:, [f["arms"].tolist().index(k) for k in ARMS]]
        truth = np.unpackbits(f["labels"], axis=1, count=66)[:, 44:]
    return z, words, truth


def data(group):
    z, current, y = archived(group)
    with np.load(HERE / (group + ".npz")) as f:
        assert f["periods"].tolist() == periods(group)
        assert f["arms"].tolist() == list(ARMS) and list(f["lags"]) == list(LAGS)
        for k in ("t", "assets", "asset"):
            np.testing.assert_array_equal(z[k], f[k])
        frozen = np.unpackbits(f["frozen"], axis=1, count=22)
        old, scaled = f["codes"].transpose(1, 0, 2)
        past, counts = f["ages"], f["counts"]
    months, mi = np.unique(z["t"].astype("datetime64[s]").astype("datetime64[M]"), return_inverse=True)
    # Counts: fold, (fixed, scaled-old, new), arm, code, 1 + 22 fixed + 22 moving.
    assert counts.shape == (12, 3, 3, 32, 45)
    books = np.empty((2, 12, 3, 3, 32, 22))
    for m, block in enumerate(counts):
        for k, setup in enumerate(block):
            for j, table in enumerate(setup):
                for s, start in enumerate((1, 23)):
                    books[s, m, k, j] = solve(table[:, 0], table[:, start:start+22])
    for a in (old, scaled):
        np.testing.assert_array_equal(a[mi == 0], current[mi == 0])
    np.testing.assert_array_equal(frozen[mi == 0], y[mi == 0])
    np.testing.assert_array_equal(books[0, 0, 0], books[1, 0, 2])
    np.testing.assert_array_equal(books[:, :, 1, 2], books[:, :, 2, 2])
    return z, mi, months, (old, scaled, current), (frozen, y), books, past


def families(prediction, target):
    sq = np.square(prediction - target)
    return np.add.reduceat(sq, [0,8,13,16,19], axis=1) / np.array([8,5,3,3,3])


def decompose(code, target, book):
    # Post-hoc identity on each month, not a target-market fit used for prediction.
    eye = np.eye(32)[code]
    n = eye.sum(0)[:, None]
    mean = target.mean(0)
    freq = (eye.T @ target) / np.maximum(n, 1)
    sizes = np.array([8, 5, 3, 3, 3])
    weights = np.repeat(.2 / sizes, sizes)
    return dict(uncertainty=(mean*(1-mean)) @ weights,
                resolution=((freq-mean)**2 * n).sum(0) @ weights / len(code),
                calibration=((freq-book)**2 * n).sum(0) @ weights / len(code))


def calendar(z, rows):
    m = {k: z[k][rows] for k in ("t", "asset")}
    m["previous"] = np.zeros(len(m["t"]))
    meta = dict(hours=len(np.unique(m["t"])), assets=z["assets"])
    return Calendar(meta, m, 168)


def compare(clock, left, right):
    r = clock.paired(left, right)
    ci = r["blocks"]["168"]
    return dict(n=r["n"], left=r["model"], right=r["reference"], gain_pct=r["percent"],
                lo=ci["percent"][0], hi=ci["percent"][1], p=ci["p"],
                wins=r["wins"], assets=r["assets"], months_won=sum(x>0 for x in r["monthly"]),
                months=len(r["monthly"]), omit_low=r["loo"][0], omit_high=r["loo"][1])


def score(group, label, z, mi, months, ids, answer, books, output):
    # Never use the updated codebook with an old table of unrelated word IDs.
    truth = ("initial", "moving")[label]
    initial = books[0, 0, 0]
    choices = [("fixed", 0, None), ("units", 1, None), ("table", 0, label),
               ("both", 1, label), ("monthly", 2, label)]
    if label == 0:
        choices.append(("as_used", 2, 1))
    full, omit = {}, {}
    for name, setup, table in choices:
        for a, arm in enumerate(ARMS):
            alias = name + "_" + arm
            number = ids[setup][:, a]
            prediction = (initial[a, number] if table is None else
                          books[table, mi, setup, a, number])
            parts = families(prediction, answer)
            del prediction
            full[alias], omit[alias] = parts.mean(1), parts[:, :4].mean(1)
            for k, m in enumerate(months):
                take = mi == k
                means = parts[take].mean(0)
                book = initial[a] if table is None else books[table, k, setup, a]
                d = decompose(number[take], answer[take], book)
                assert abs(d["uncertainty"] - d["resolution"] + d["calibration"] - means.mean()) < 1e-10
                output["months"].append(dict(group=group, truth=truth, month=m, age=k,
                    markets=len(np.unique(z["asset"][take])), n=int(take.sum()), reader=alias,
                    brier=means.mean(), no_jump=means[:4].mean(), **d, **dict(zip(FAMILIES,means))))
    complete = np.bincount(z["asset"], minlength=len(z["assets"])) == len(np.unique(z["t"]))
    for window, keep in (("after", mi>0), ("last", mi>=9), ("balanced", (mi>0)&complete[z["asset"]])):
        clock = calendar(z, keep)
        pairs = [(a,b) for w,a,b in PRIMARY if w == ("after" if window=="balanced" else window)]
        if window == "after":
            for arm in ARMS:
                for left, right in (("units","fixed"), ("table","fixed"), ("both","units"),
                                   ("both","table"), ("monthly","both"), ("monthly","fixed")):
                    pair = (left+"_"+arm, right+"_"+arm)
                    if pair not in pairs and not (arm=="C" and right=="both"):
                        pairs.append(pair)
                if label == 0:
                    pairs.append(("as_used_"+arm, "fixed_"+arm))
        # Post-hoc maintenance illustration. These rows do not enter the eight tests.
        extra = []
        if window == "last":
            extra = [(s+"_"+k, "monthly_C") for s in ("fixed", "table", "monthly") for k in ("W", "V")]
            pairs.extend(extra)
        for a, b in pairs:
            primary = (window,a,b) in PRIMARY
            for task, values in (("all",full), ("no_jump",omit)):
                if task=="no_jump" and (window=="balanced" or not primary):
                    continue
                stats = compare(clock, values[a][keep], values[b][keep])
                scope = "primary" if primary and label == 0 and task == "all" else "secondary"
                if (a,b) in extra:
                    scope = "posthoc"
                row = dict(group=group, truth=truth, period=window, task=task,
                           candidate=a, reference=b, **stats, holm="", result="", scope=scope)
                output["pairs"].append(row)


def age(group, z, mi, now, past, target, books, output):
    keep = mi >= max(LAGS)
    m = mi[keep]
    clock = calendar(z, keep)
    for a, arm in enumerate(ARMS):
        for lag, code in zip((0, *LAGS), (now[keep, a], *past[:, :, a].T)):
            p = books[1, m-lag, 2, a, code]
            err = families(p, target[keep]).mean(1)
            if lag == 0:
                current = err
                continue
            output["ages"].append(dict(group=group, months_old=lag, arm=arm,
                                        **compare(clock, current, err)))


def illustrate(g, month, dates, words, truth, books, output):
    # Descriptive example selected after scoring. Show all W codes for this event.
    event = 20  # concentration > .50
    with np.load(HERE / (g + ".npz")) as f:
        counts = f["counts"][:, 0, 0]
    for i, date in enumerate(dates):
        take = month == i
        code = words[take, 0]
        n = np.bincount(code, minlength=32)
        y = np.bincount(code, truth[take, event], minlength=32)
        for j in range(32):
            output["example"].append(dict(group=g, month=date, frozen_w=j,
                dev_n=counts[i,j,0], dev_hits=counts[i,j,1+event],
                fixed=books[0,0,0,0,j,event], table=books[0,i,0,0,j,event],
                test_n=n[j], test_hits=int(y[j])))


def run(save=False):
    output = dict(months=[], pairs=[], ages=[], changes=[], example=[])
    for g in GROUPS:
        z, month, dates, ids, answers, books, past = data(g)
        for j, outcome in enumerate(answers):
            score(g, j, z, month, dates, ids, outcome, books, output)
        age(g, z, month, ids[2], past, answers[1], books, output)
        illustrate(g, month, dates, ids[0], answers[0], books, output)
        for k, m in enumerate(dates):
            keep = month == k
            d = answers[0][keep] != answers[1][keep]
            changes = (ids[0][keep] != ids[1][keep]).sum(0)
            output["changes"].append(dict(group=g, month=m, n=int(keep.sum()),
                rows_changed=int(d.any(1).sum()), labels_changed=int(d.sum()),
                **{"rescaled_"+name:n for name,n in zip(ARMS,changes)},
                **dict(zip(FAMILIES, np.add.reduceat(d.sum(0), [0,8,13,16,19])))))
    rows = [[r for r in output["pairs"] if r["truth"]=="initial" and r["task"]=="all"
             and (r["period"],r["candidate"],r["reference"]) == p] for p in PRIMARY]
    for key, pair, adj in zip(PRIMARY, rows, holm([max(r["p"] for r in p) for p in rows])):
        assert [r["group"] for r in pair] == list(GROUPS)
        direction = "open"
        if adj < .05 and all(r["lo"] > 0 for r in pair):
            direction = "left"
        if adj < .05 and all(r["hi"] < 0 for r in pair):
            direction = "right"
        for r in pair:
            r.update(holm=adj, result=direction)
        print(*key, *(round(r["gain_pct"],4) for r in pair), "holm", round(adj,5), direction)
    if save:
        for name, lines in output.items():
            with (HERE/(name+".csv")).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(lines[0]))
                w.writeheader()
                w.writerows(lines)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    run(p.parse_args().save)
