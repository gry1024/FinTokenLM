"""Quarter-weight forecasts after delayed calibration. NumPy, SciPy and packaged rows only."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
import json

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
import numpy as np
from proof.read import load, Calendar, holm, test
from calibration.online import replay, DAY
from calibration.diagnostic import decompose

NAMES = {"X": "raw", "M": "word", "noW": "base", "repeat": "repeat", "shape": "shape"}
STAGES = ("raw", "pooled", "online", "state")


def issued(t, r, a, p, y, high, names):
    """Preserve the issuance mask. Neither original model is fit on these rows."""
    target = np.full((len(t), len(names)), np.nan)
    target[r, a] = y
    source = np.full_like(target, np.nan)
    source[r, a] = p
    shared, local, history = replay(t, source, target)
    assert not len(history) or np.all(history[:, 1] <= history[:, 0])
    # Reuse the same calibrator, but ask it to learn two independent maps.
    separate = np.empty_like(p)
    for mask in (~high, high):
        selected = np.full_like(target, np.nan)
        selected[r[mask], a[mask]] = y[mask]
        _, z, hist = replay(t, source, selected)
        assert not len(hist) or np.all(hist[:, 1] <= hist[:, 0])
        separate[mask] = z[r[mask], a[mask]]
    return dict(raw=p, pooled=shared[r, a], online=local[r, a], state=separate)


def concordance(z, x, m, actual):
    """Every opposite-label pair in the same UTC date, asset and pre-issue state."""
    seconds = z["t"].astype("i8")
    day = seconds // DAY
    day = day - day.min()
    slot = seconds // 3600 % 24
    asset = z["asset"].astype("i8")
    high = (z["previous"] > 1).astype("i8")
    index = ((day * (asset.max() + 1) + asset) * 2 + high) * 24 + slot
    table = np.full(index.max() + 25, -1, dtype="i8")
    table[index] = np.arange(len(index))
    nday = int(day.max() + 1)
    counts = np.zeros((nday, 5))
    # Each pair is constructed once, from its earlier member.
    for lag in range(1, 24):
        j = table[index + lag]
        a = np.flatnonzero((slot + lag < 24) & (j >= 0) & (actual != actual[j]))
        b = j[a]
        pos = np.where(actual[a], a, b)
        neg = np.where(actual[a], b, a)

        def win(values):
            return (values[pos] > values[neg]) + 0.5 * (values[pos] == values[neg])

        old, new = win(x), win(m)
        counts[:, 0] += np.bincount(day[a], minlength=nday)
        for i, val in enumerate((old, new, np.maximum(new - old, 0), np.maximum(old - new, 0)), 1):
            counts[:, i] += np.bincount(day[a], weights=val, minlength=nday)

    def skill(s):
        return 100 * (s[..., 2] - s[..., 1]) / s[..., 0]

    base = counts.sum(0)
    rng = np.random.default_rng(22185)
    full, part = divmod(nday, 7)
    starts = rng.integers(nday, size=(6000, full + int(part > 0)), dtype=np.int32)
    cs = np.vstack([np.zeros(5), np.cumsum(np.vstack([counts, counts[:7]]), axis=0)])
    i = starts[:, :full]
    sums = (cs[i + 7] - cs[i]).sum(1)
    if part:
        i = starts[:, -1]
        sums += cs[i + part] - cs[i]
    delta = skill(base)
    ci, p = test(skill(sums[sums[:, 0] > 0]), delta)
    return dict(
        pairs=int(base[0]),
        X=base[1] / base[0],
        M=base[2] / base[0],
        gained=base[3],
        lost=base[4],
        pp=delta,
        ci=ci,
        p=p,
    )


def compare(clock, y, m, x, mask):
    v = clock.paired((y - m) ** 2, (y - x) ** 2, mask)
    b = v["blocks"]["168"]
    hit = m >= 0.2
    older = x >= 0.2

    def changes(d):
        return {
            "added": int((mask & d & hit & ~older).sum()),
            "lost": int((mask & d & older & ~hit).sum()),
        }

    return dict(
        n=v["n"],
        brier=v["model"],
        ref=v["reference"],
        absolute=v["absolute"],
        gain=v["percent"],
        ci=b["percent"],
        p=b["p"],
        events=int(y[mask].sum()),
        hits=changes(y),
        false_alerts=changes(~y),
        wins=v["wins"],
        assets=v["assets"],
        months_better=sum(k > 0 for k in v["monthly"] if k is not None),
        months=len(v["monthly"]),
        loo=v["loo"],
    )


def group_report(group):
    meta, z = load(group)
    t, r = np.unique(z["t"].astype("i8"), return_inverse=True)
    a = z["asset"]
    y = z["y"] > 1
    high = z["previous"] > 1
    clock = Calendar(meta, z, 168)
    x = z["p__raw"].astype(float)
    m = 0.75 * x + 0.25 * z["p__word"].astype(float)
    ranks = concordance(z, x, m, y)
    print("within-day matched rank", ranks, flush=True)
    observed = np.full((len(t), len(meta["assets"])), np.nan)
    observed[r, a] = y
    scores = {}
    candidates = {}
    for name, key in NAMES.items():
        p = x if name == "X" else 0.75 * x + 0.25 * z["p__" + key].astype(float)
        u = issued(t, r, a, p, y, high, meta["assets"])
        candidates[name] = u
        # Diagnostic only. Full-year outcomes are never used to correct issued forecasts.
        b = np.full_like(observed, np.nan)
        b[r, a] = p
        diag = decompose(b, observed)
        scores[name] = dict(
            corp={k: diag[k] for k in ("brier", "unc", "mcb", "dsc", "potential")},
            stages={k: dict(expected=q.sum(), brier=((q - y) ** 2).mean()) for k, q in u.items()},
        )
        print(
            name, {k: round(q["brier"], 9) for k, q in scores[name]["stages"].items()}, flush=True
        )
    bystage = {}
    all_rows = np.ones(len(x), bool)
    for stage in STAGES:
        candidate = candidates["M"][stage]
        bystage[stage] = {
            k: compare(clock, y, candidate, o[stage], all_rows)
            for k, o in candidates.items()
            if k != "M"
        }
    pre = {
        name: compare(clock, y, candidates["M"]["online"], candidates["X"]["online"], mask)
        for name, mask in (("normal", ~high), ("high", high))
    }
    primary = bystage["online"]["X"]
    brier_p, auc_p = holm([primary["p"], ranks["p"]])
    for item, pval in [(primary, brier_p), (ranks, auc_p)]:
        item["holm"] = pval
        item["passed"] = bool(pval < 0.05 and item["ci"][0] > 0)
    a0, b0 = scores["X"]["corp"], scores["M"]["corp"]
    corp = dict(calibration=a0["mcb"] - b0["mcb"], discrimination=b0["dsc"] - a0["dsc"])
    np.testing.assert_allclose(
        sum(corp.values()), bystage["raw"]["X"]["absolute"], rtol=0, atol=1e-12
    )
    print("primary Brier", primary, "\nrank", ranks, "\nCORP", corp, flush=True)
    return dict(
        group=group,
        n=len(y),
        events=int(y.sum()),
        assets=len(np.unique(a)),
        hours=len(t),
        scores=scores,
        comparisons=bystage,
        previous=pre,
        ranks=ranks,
        corp=corp,
    )


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("group", choices=("transfer", "prior"))
    parsed = cmd.parse_args()
    out = group_report(parsed.group)
    (HERE / (parsed.group + ".json")).write_text(
        json.dumps(out, ensure_ascii=False, allow_nan=False, indent=1) + "\n", encoding="utf-8"
    )
