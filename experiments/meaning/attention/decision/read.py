"""Reproduce the decision comparisons from shipped row IDs and calibration counts."""

from __future__ import annotations
import sys
import csv
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[4]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from meaning.attention.decision.settings import HERE, FOLDS, archive, CODES, GATES, TASKS, GROUPS
from meaning.attention.decision.wire import rank_weights, capacity, wire_type
import numpy as np
from proof.read import Calendar

DRAWS = 20000
LINKED = ("W", "V", "U_W", "U_V")
BASELINE = [
    "random",
    *CODES,
    "U0",
    *["U_" + k for k in CODES],
    "L",
    "Q",
    "pooled",
    "teacher",
    *["L_" + s for s in LINKED],
]
MAIN = [
    pair
    for arm in ("W", "V")
    for pair in ((arm, "P"), (arm, "L"), ("U_" + arm, "U0"), ("U_" + arm, "U_P"), ("U_" + arm, "L"))
]


def reader(n, y):
    """One unpenalized intercept, and a coefficient per ID with penalty 128."""
    norm = n + 128.0
    bias = (y / norm[:, None]).sum(-2) / (n / norm).sum()
    return np.rint(10000 * (y + 128 * bias[..., None, :]) / norm[:, None]).astype("u2")


def cohort(g):
    d = archive(g)
    t = d["t"]
    asset = d["asset"]
    stamps, h = np.unique(t, return_inverse=True)
    pos = h, asset
    shape = len(stamps), 16
    mask = np.zeros(shape, bool)
    mask[pos] = True
    assert mask.sum() == len(t)

    def dense(values):
        out = np.zeros((*shape, values.shape[1]), values.dtype)
        out[pos] = values
        return np.swapaxes(out, 1, 2)

    answers = d["known"]
    raw = {s: np.empty((len(t), 9), "u2") for s in BASELINE}
    raw["random"][:] = 0
    category = np.zeros((len(t), 3), "u1")
    category[answers, :2] = d["magnitude"]
    for i, m in enumerate(d["periods"]):
        idx = np.flatnonzero(d["month"] == m)
        with np.load(FOLDS / (m + ".npz")) as f:
            assert f["arms"].tolist() == list(CODES) and f["markets"].tolist() == d["names"]
            code = np.column_stack([d["old"][idx], f["ids"]])
            code[np.ix_(~answers[idx], [1, 5])] = f["extra"]
            rank = f["rank"]
            levels = np.stack((rank & 15, rank >> 4), axis=-1).reshape(-1, 12)
            category[idx, 2] = f["peak"]
            counts = f["n"]
            yes = f["raw"]
            scaled = f["scaled"]
        for a, k in enumerate(CODES):
            symbols = code[:, a]
            raw[k][idx] = reader(counts[a], yes[a])[symbols]
            raw["U_" + k][idx] = reader(counts[a], scaled[a])[asset[idx], symbols]
        raw["U0"][idx] = np.rint(10000 * scaled[0].sum(1) / counts[0].sum())[asset[idx]]
        raw["teacher"][idx] = levels[:, :9]
        raw["L"][idx] = np.repeat(levels[:, 9:], 3, axis=1)
        raw["pooled"][idx] = raw["L"][idx]
        use_pairs = np.array([wire_type("Q", int(n))[0] == "Q" for n in range(8, 17)])
        use = use_pairs[mask.sum(1)[h[idx]] - 8]
        raw["Q"][idx] = np.where(use[:, None], raw["teacher"][idx], raw["L"][idx])
    for k in LINKED:
        # Same source probabilities, shared across the three gates. Only
        # transmission and threshold pooling differ from the word receiver.
        group_score = raw[k].reshape(-1, 3, 3).sum(2)
        raw["L_" + k] = np.repeat(group_score, 3, axis=1).astype("u2")
    np.testing.assert_array_equal(category[answers] >= 2, d["medium"][answers])
    y = np.zeros((len(t), 9), bool)
    y[answers] = (d["rel"][:, :, None] & (category[answers, :, None] > np.arange(3))).reshape(-1, 9)
    return (
        dict(stamps=stamps, mask=mask, y=dense(y), missing=(h[~answers], asset[~answers])),
        {k: dense(v) for k, v in raw.items()},
    )


def curve(mode):
    """Expected weights, indexed by client policy, roster size and tie positions."""
    values = np.zeros((2, 17, 17))
    for n in range(8, 17):
        cap = n if mode == "ordinary" else wire_type(mode, n)[1]
        for s, r in enumerate(((n + 1) // 2, n)):
            weights = rank_weights(n, r, cap)
            values[s, n, 1 : n + 1] = np.cumsum(weights)
            values[s, n, n:] = 2
    return values


def outcomes(d, forecasts):
    """Two expected selections. Ties are averaged over all occupied ranks."""
    mask = d["mask"]
    n = mask.sum(1)[:, None, None]
    idx = np.arange(16, dtype="u1")
    mh, ma = d["missing"]
    visits = {}
    for key, p in forecasts.items():
        mode = "L" if key.startswith("L_") else key if key in ("L", "Q") else "ordinary"
        cumulative = curve(mode)
        x = np.where(mask[:, None, :], p.astype("i4"), -1)
        order = np.argsort(-x, axis=2)
        sorted_x = np.take_along_axis(x, order, axis=2)
        starts = np.diff(sorted_x, axis=2, prepend=-2) != 0
        stops = np.diff(sorted_x, axis=2, append=-2) != 0
        left = np.maximum.accumulate(np.where(starts, idx, 0), axis=2)
        right = np.minimum.accumulate(np.where(stops, idx + 1, 16)[:, :, ::-1], axis=2)[:, :, ::-1]
        for j, setting in enumerate(("private", "all")):
            c = cumulative[j]
            weight = (c[n, right] - c[n, left]) / (right - left)
            assigned = np.empty_like(weight)
            np.put_along_axis(assigned, order, weight, axis=2)
            assert (assigned * ~mask[:, None, :]).sum() == 0
            np.testing.assert_allclose(assigned.sum(2), 2, atol=1e-12)
            visits[setting, key] = ((assigned * d["y"]).sum(2), assigned[mh, :, ma])
    return visits


def impact(outcome, unknown, columns):
    """Marginal answers follow the nested absolute gates; an unknown can meet 0,1,2 or 3."""
    if columns is None:
        columns = np.arange(9)
    mean = outcome[:, columns].mean(1)
    z = np.zeros_like(unknown)
    z[:, columns] = unknown[:, columns] / len(columns)
    accumulated = z.reshape(len(unknown), 3, 3).cumsum(2)
    low = np.minimum(0, accumulated.min(2)).sum(1)
    high = np.maximum(0, accumulated.max(2)).sum(1)
    return mean, low, high


def bounds(x, low, high):
    total = x.sum()
    return 100 * (total + low.sum()) / (2 * len(x)), 100 * (total + high.sum()) / (2 * len(x))


def make_clock(t):
    stubs = np.zeros(len(t), int)
    clock = Calendar(
        dict(hours=len(t), assets=("sum",)), dict(t=t, asset=stubs, previous=stubs), 168
    )
    clock.draw = np.random.default_rng(22185).integers(
        clock.n, size=(DRAWS, (clock.n + 167) // 168), dtype=np.int32
    )
    denom = 2 * clock.resample(np.ones(len(t)))
    return lambda x: 100 * clock.resample(x) / denom


def paired(d, visits, summary):
    """Hourly differences always keep all markets, tasks and thresholds together."""
    mh = d["missing"][0]
    boot = make_clock(d["stamps"])
    rows = []
    for a, b in MAIN:
        ap, au = visits["private", a]
        bp, bu = visits["private", b]
        for i, name in enumerate(("mean", *TASKS)):
            subset = None if i == 0 else np.arange(3 * (i - 1), 3 * i)
            avg, lo, hi = impact(ap - bp, au - bu, subset)
            l, h = bounds(avg, lo, hi)
            lower = avg + np.bincount(mh, weights=lo, minlength=len(avg))
            upper = avg + np.bincount(mh, weights=hi, minlength=len(avg))
            x = boot(lower)
            y = boot(upper) if len(mh) else x
            qlo, slo = np.quantile(x, [0.025, 0.00125])
            qhi, shi = np.quantile(y, [0.975, 0.99875])
            row = dict(
                task=name,
                arm=a,
                other=b,
                diff_min=l,
                diff_max=h,
                low=qlo,
                high=qhi,
                family_low=slo if i == 0 else "",
                family_high=shi if i == 0 else "",
            )
            rows.append(row)
            if i == 0:
                summary[a + "/" + b] = dict(delta=[l, h], ci=[qlo, qhi], wide=[slo, shi])
    return rows


def evaluate(g):
    d, p = cohort(g)
    visits = outcomes(d, p)
    meta = dict(hours=len(d["stamps"]), checks=2 * len(d["stamps"]), unknown=len(d["missing"][0]))
    details = []
    keys = [("mean", None)] + [(k, np.arange(3 * j, 3 * j + 3)) for j, k in enumerate(TASKS)]
    keys += [
        (k + str(int(v)), np.array([3 * j + i]))
        for j, k in enumerate(TASKS)
        for i, v in enumerate(GATES[j])
    ]
    for setting in ("private", "all"):
        rates = {}
        for key in BASELINE:
            x, z = visits[setting, key]
            for task, col in keys:
                lo, hi = bounds(*impact(x, z, col))
                details.append(
                    dict(
                        group=g,
                        setting=setting,
                        method=key,
                        task=task,
                        rate_min=lo,
                        rate_max=hi,
                        hits_min=lo * meta["checks"] / 100,
                        hits_max=hi * meta["checks"] / 100,
                    )
                )
                if task == "mean":
                    rates[key] = [lo, hi]
        meta[setting] = rates
    meta["transmission"] = {}
    for a, b in [(k, "L_" + k) for k in LINKED] + [("teacher", "pooled"), ("pooled", "L")]:
        ap, au = visits["private", a]
        bp, bu = visits["private", b]
        meta["transmission"][a + "/" + b] = bounds(*impact(ap - bp, au - bu, None))
    meta["tests"] = {}
    tests = [dict(group=g, **row) for row in paired(d, visits, meta["tests"])]
    return meta, details, tests


def payloads():
    for n in range(8, 17):
        k, b, q = capacity(n)
        for action in ("L", "Q"):
            how, cap, bits = wire_type(action, n)
            mass = rank_weights(n, (n + 1) // 2, cap)
            yield dict(
                active=n,
                budget=n * 5,
                option=action,
                wire=how,
                transmit=bits,
                names_per_list=cap,
                nine_pairs_bits=q,
                private_fallback_pct=100 * sum(mass[cap:]) / 2,
            )


def write(path, rows):
    with (HERE / path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    k: round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                    for k, v in r.items()
                }
            )


def main():
    output = {}
    rates = []
    tests = []
    for g in GROUPS:
        meta, r, t = evaluate(g)
        output[g] = meta
        rates.extend(r)
        tests.extend(t)
        print(
            g, "private", [(key, round(float(v[0]), 3)) for key, v in meta["private"].items()], flush=True
        )
    write("payload.csv", list(payloads()))
    write("rates.csv", rates)
    write("tests.csv", tests)
    (HERE / "summary.json").write_text(
        json.dumps(output, allow_nan=False, ensure_ascii=False, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
