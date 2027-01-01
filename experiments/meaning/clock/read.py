"""Re-estimate each table and replay the six calibration policies. NumPy only."""
from pathlib import Path
import argparse
import csv
import os
import sys

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[k] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
import numpy as np
from proof.read import Calendar, holm
from meaning.revision.read import DATA, solve

DEV = ("late", "first")
CHECK = ("transfer", "early", "prior")
STEPS = (5, 15, 60)
CASES = ("all", "hour", "half", "shift", "online", "both")
FAMILIES = ("volatility", "trades", "displacement", "flow", "jump")
WEIGHT = np.repeat(1 / np.array([8, 5, 3, 3, 3]) / 5, [8, 5, 3, 3, 3])
PRIOR = 256.
MAIN = (("W.hour/C.hour", 5), ("W.hour/W.all", 5), ("W.hour/W.shift", 5),
        ("W.hour/W.half", 5), ("W.hour/W.all", 60), ("W.hour/C.hour", 60))


def panel(group):
    if group in DEV:
        with np.load(DATA / (group + ".npz")) as f:
            z = {k:f[k] for k in ("t", "asset", "assets")}
            codes = {k:f["codes"][:, i] for i,k in enumerate(f["arms"]) if k in ("W", "C", "S", "H", "V", "D")}
            truth = np.unpackbits(f["labels"], axis=1, count=66)
    else:
        with np.load(HERE.parent / "data" / (group + ".npz")) as f:
            z = {k:f[k] for k in ("t", "asset")}
            codes = {"W":f["codes"][:, 3], "S":f["codes"][:, 4]}
            truth = np.unpackbits(f["labels"], axis=1, count=66)
        with np.load(HERE.parent / "challenge" / (group + ".npz")) as f:
            codes.update(C=f["C"], H=f["H"])
        with np.load(HERE / (group + ".npz")) as f:
            assert len(truth) == f["n"].item()
            z["assets"] = f["assets"]
            codes.update(zip(("V","D"), f["extra"].T))
            truth.reshape(-1)[f["flip"]] ^= 1
    z["t"] = z["t"].astype("i8")
    z["previous"] = np.zeros(len(z["t"]))
    return z, codes, truth


def rounded(value):
    return np.rint(10000 * value.clip(0, 1)) / 10000


def tables(month):
    with np.load(HERE / "fit" / (str(month) + ".npz")) as store:
        names, phase = list(store["arms"]), store["phase"].astype(float)
        if "all" in store:
            n, cross = store["all"][:, :, 0], store["all"][:, :, 1:]
        else:
            with np.load(DATA / "fit" / (str(month) + ".npz")) as original:
                ix = [list(original["fields"]).index(k) for k in names]
                n, cross = original["n"][ix], original["cross"][ix]
    result = {}
    for i, name in enumerate(names):
        base = solve(n[i], cross[i])
        size = phase[:,i,:,:1]
        y = phase[:,i,:,1:]
        hour, half = rounded((PRIOR * base + y) / (PRIOR + size))
        correction = (y[0] - size[0] * base).sum(0) / (size[0].sum() + 32 * PRIOR)
        result[name] = np.stack([base, hour, half, rounded(base + correction)])
    return result


def feedback(t, ids, truth, init):
    # Only same-month observations of the same word are pooled across this panel.
    # All copies at the same timestamp see the identical prior. Each prefix is
    # integer-valued and ends at the latest fully settled target of this horizon.
    answers = np.empty((2, len(t), 66))
    for word in range(32):
        rows = np.flatnonzero(ids == word)
        if not len(rows):
            continue
        stamps = t[rows]
        prefix = np.empty((len(rows)+1, 66), "i4")
        prefix[0] = 0
        np.cumsum(truth[rows], axis=0, dtype="i4", out=prefix[1:])
        for h, minutes in enumerate((5, 15, 65)):
            settled = np.searchsorted(stamps, stamps - minutes * 60, side="right")
            j = slice(22*h, 22*h+22)
            answers[:, rows, j] = rounded((PRIOR * init[:, word, None, j] + prefix[settled, j]) /
                                          (PRIOR + settled[:, None]))
    return answers


def policies(t, ids, truth, lookup):
    for table in lookup:
        yield table[ids]
    yield from feedback(t, ids, truth, lookup[:2])


def evaluate(group, out):
    z, codes, target = panel(group)
    n, t = len(target), z["t"]
    assert np.all(np.diff(t) >= 0) and np.all(t % 3600 == 0)
    month = t.astype("datetime64[s]").astype("datetime64[M]")
    clock = Calendar(dict(hours=len(np.unique(t)), assets=z["assets"]), z, 168)
    err = {f"{k}.{a}": np.empty((n, 3)) for k in codes for a in CASES}
    parts = {k:np.zeros((3,22)) for k in err}
    reliability = {k:np.zeros(3) for k in err}
    resolution = {k:np.zeros(3) for k in codes}
    uncertainty = np.zeros(3)
    for m in np.unique(month):
        rows = np.flatnonzero(month == m)
        y = target[rows]
        lookup = tables(m)
        avg = y.mean(0)
        uncertainty += len(y) * (avg * (1 - avg)).reshape(3,22) @ WEIGHT
        for k, code in codes.items():
            ids = code[rows]
            tab = lookup[k]
            hot = np.eye(32)[ids]
            counts = hot.sum(0)[:, None]
            rates = hot.T @ y / np.maximum(1, counts)
            resolution[k] += (counts * (rates - avg)**2).sum(0).reshape(3,22) @ WEIGHT
            for i, pred in enumerate(policies(t[rows], ids, y, tab)):
                key = f"{k}.{CASES[i]}"
                sq = ((pred - y)**2).reshape(-1,3,22)
                err[key][rows] = sq @ WEIGHT
                parts[key] += sq.sum(0)
                if i < len(tab):
                    reliability[key] += (counts * (rates - tab[i])**2).sum(0).reshape(3,22) @ WEIGHT
    for key, scores in err.items():
        arm, variant = key.split(".")
        fixed = variant not in ("online", "both")
        if fixed:
            np.testing.assert_allclose(uncertainty - resolution[arm] + reliability[key], scores.sum(0))
        for h, minutes in enumerate(STEPS):
            means = [a.mean()/n for a in np.split(parts[key][h], [8, 13, 16, 19])]
            out["scores"].append(dict(group=group, reader=key, minutes=minutes, rows=n,
                brier=scores[:,h].mean(), gain_vs_all=100*(1-scores[:,h].sum()/err[arm+".all"][:,h].sum()),
                uncertainty=uncertainty[h]/n if fixed else "",
                resolution=resolution[arm][h]/n if fixed else "",
                calibration=reliability[key][h]/n if fixed else "", **dict(zip(FAMILIES, means))))

    pairs = [f"W.{a}/C.{a}" for a in CASES]
    pairs += ["W.hour/W.all", "W.hour/W.shift", "W.hour/W.half", "W.online/W.all", "W.both/W.hour"]
    if "V" in codes:
        pairs += ["V.hour/C.hour", "V.online/C.online", "V.both/C.both"]
    for pair in pairs:
        left, right = pair.split("/")
        for h, minutes in enumerate(STEPS):
            result = clock.paired(err[left][:,h], err[right][:,h])
            ci = result["blocks"]["168"]
            out["pairs"].append(dict(group=group, pair=pair, minutes=minutes, n=n,
                drop_pct=result["percent"], lo=ci["percent"][0], hi=ci["percent"][1], p=ci["p"],
                left=result["model"], right=result["reference"], wins=result["wins"], markets=result["assets"],
                months=sum(x is not None and x > 0 for x in result["monthly"]), total_months=len(result["monthly"])))
    print(group, n, flush=True)
    for m in CASES:
        d = 100 * (1 - err["W."+m].sum(0) / err["C."+m].sum(0))
        print("  W/C", m, np.round(d,4), flush=True)


def write(dest, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with dest.open("w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def phase_rows():
    # Source-only rates. Consecutive folds overlap, so they are not independent samples.
    rows = []
    for file in sorted((HERE / "fit").glob("*.npz")):
        with np.load(file) as f:
            counts = f["base"]
        for phase, row in enumerate(counts):
            p = row[1:] / row[0]
            rows.append(dict(month=file.stem, minute=phase*5, n=row[0], rv5_gt1=p[3], n5_gt1=p[10],
                             up5=p[14], flow5_positive=p[17], jump5_gt_half=p[20],
                             rv60_gt1=p[47], n60_gt1=p[54]))
    return rows


def run(dev_only=False, save=False):
    out = {"pairs":[], "scores":[]}
    for g in DEV if dev_only else DEV + CHECK:
        evaluate(g, out)
    if not dev_only:
        tests = [[r for r in out["pairs"] if r["group"] in CHECK and r["minutes"] == t and r["pair"] == k]
                 for k,t in MAIN]
        for rows, adjusted in zip(tests, holm([max(r["p"] for r in v) for v in tests])):
            assert len(rows) == len(CHECK)
            good = adjusted < .05 and all(r["lo"] > 0 for r in rows)
            bad = adjusted < .05 and all(r["hi"] < 0 for r in rows)
            for r in rows:
                r.update(holm=adjusted, result="left" if good else "right" if bad else "open")
            print(rows[0]["pair"], rows[0]["minutes"], round(adjusted,6), rows[0]["result"])
        if save:
            out["phase"] = phase_rows()
            for filename, rows in out.items():
                write(HERE / (filename + ".csv"), rows)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--dev-only", action="store_true")
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    run(args.dev_only, args.save)
