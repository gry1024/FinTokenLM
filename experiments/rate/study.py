"""Summaries, synchronized bootstrap and the historical cost-constrained screen."""

from __future__ import annotations

import csv
import json
import resource
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from rate.channels import candidates
from rate.data import ROOT, load, paths, periods
from rate.evaluate import write

RETENTION = np.array([0.8, 0.8, 0.9])
AXES = ("risk", "speed", "mean")
COSTS = ("wire", "encoder", "reader0", "reader1", "shared", "raw", "total", "unicast", "network")
CLOCKS = ("mapping_s", "calibration_s", "emit_s", "pack_s", "read_s")
SEARCH = [k for k, r, c, b in candidates() if b <= 8]


def three(a):
    return np.concatenate([a, a.mean(-1, keepdims=True)], axis=-1)


def values(z):
    return {k: float(v) for k, v in z.items() if k != "name"}


def pool(group):
    names = []
    monthly = []
    loss = []
    n = []
    ts = []
    counts = []
    totals = []
    cal = []
    times = []
    month_names = periods(group)
    for m in month_names:
        source, folder = paths(group, m)
        f = load(folder / "metrics.npz")
        with open(folder / "manifest.csv") as stream:
            rows = list(csv.DictReader(stream))
        if not names:
            names = f["methods"].tolist()
        if names != [q["name"] for q in rows] or names != f["methods"].tolist():
            raise ArithmeticError("methods out of order")
        counts.append([values(r) for r in rows])
        n.append(f["n"])
        ts.append(f["t"])
        loss.append(f["results"][:, :, :, 0].copy())
        totals.append(f["results"].sum(1))
        monthly.append(f["observed"].sum(0))
        cal.append(f["cal"])

        def timer(path):
            with np.load(path) as d:
                return float(d["seconds"])

        times.append(
            {
                "month": m,
                "vocab": timer(source / "vocab.npz"),
                "cal": timer(source / "cal.npz"),
                "evaluation": timer(folder / "evaluation.npz"),
            }
        )
    n = np.concatenate(n)
    t = np.concatenate(ts)
    if np.any(np.diff(t) <= 0) or np.any(t % 3600):
        raise ArithmeticError("misordered origins")
    clock = (t - t[0]) // 3600
    err = np.zeros((int(clock[-1]) + 1, len(names), 2))
    k = 0
    for item in loss:
        err[clock[k : k + item.shape[1]]] = item.swapaxes(0, 1)
        k += item.shape[1]
    return {
        "group": group,
        "months": month_names,
        "n": n,
        "t": t,
        "loss": err,
        "totals": np.array(totals),
        "counts": counts,
        "positive": np.array(monthly),
        "cal": np.array(cal),
        "names": names,
        "timings": times,
    }


def score_rows(d, which):
    many = which is None
    mask = slice(None) if many else [which]
    rows = d["totals"][mask].sum(0)
    cal = d["cal"][mask].sum(0)
    true = d["positive"][mask].sum(0)
    counts = d["counts"] if many else [d["counts"][which]]
    baseline = rows[d["names"].index("none"), :, 0]
    gain = three(100 * (1 - rows[:, :, 0] / baseline))
    for j, key in enumerate(d["names"]):

        def total(k, j=j):
            return sum(item[j][k] for item in counts)

        den = total("rows")
        frames = total("frames")
        report = {
            "name": key,
            "bits": int(counts[0][j]["bits"]),
            "origins": int(frames),
            "rows": int(den),
            "risk": gain[j, 0],
            "speed": gain[j, 1],
            "mean": gain[j, 2],
        }
        for i, axis in enumerate(AXES[:2]):
            brier, nll, prob, k3, k1, dist = rows[j, i]
            diff = cal[j, i, :, 1] - cal[j, i, :, 2]
            report.update(
                {
                    axis + "_brier": brier / den,
                    axis + "_nll": nll / den,
                    axis + "_forecast": prob / den,
                    axis + "_rate": true[i] / den,
                    axis + "_bias": (prob - true[i]) / den,
                    axis + "_ece": np.abs(diff).sum() / den,
                    axis + "_top3": k3 / frames,
                    axis + "_top1": k1 / frames,
                    axis + "_dist": dist / den,
                }
            )
        for k in COSTS:
            report[k] = int(total(k))
            report[k + "_per_row"] = total(k) / den
        for k in CLOCKS:
            v = total(k)
            report[k] = float(v) if np.isfinite(v) else ""
        for k in ("entropy", "active"):
            report[k] = sum(item[j][k] * item[j]["rows"] for item in counts) / den
        yield report


def replicate(x, width, reps=6000):
    """Columns sampled with identical UTC starts. The final block is truncated."""
    n, m, _ = x.shape
    if width == "month":
        starts = np.random.default_rng(21717).integers(0, n, (reps, n))
        freq = np.zeros((reps, n))
        np.add.at(freq, (np.arange(reps)[:, None], starts), 1.0)
        draw = (freq @ x.reshape(n, -1)).reshape(reps, m, 2)
    else:
        rng = np.random.default_rng(22017 + width)
        start = rng.integers(n, size=(reps, -(-n // width)), dtype=np.int32)
        end = start + width
        end[:, -1] -= start.shape[1] * width - n
        draw = np.empty((reps, m, 2))
        for i in range(m):
            for j in range(2):
                z = x[:, i, j]
                cs = np.r_[0.0, np.r_[z, z[:width]].cumsum()]
                draw[:, i, j] = (cs[end] - cs[start]).sum(1)
    sums = x.sum(0, keepdims=True)
    return np.concatenate([sums, draw], axis=0)


def bounds(gain, c, indices):
    """One-sided simultaneous lower bounds across candidate widths and three margins."""
    margins = gain - RETENTION * gain[:, c : c + 1]
    center = margins[0]
    deviations = margins[1:] - center
    scale = deviations.std(0, ddof=1)
    z = deviations / np.maximum(scale, 1e-12)
    maximum = np.max(z[:, indices, :], axis=(1, 2))
    critical = np.quantile(maximum, 0.95)
    unadjusted = np.quantile(margins[1:], 0.05, axis=0)
    p = (1.0 + (deviations >= center).sum(0)) / len(gain)
    return center, unadjusted, center - critical * scale, p, critical


def uncertainty(d, width):
    names = d["names"]
    baseline = names.index("none")
    loss = d["totals"][:, :, :, 0] if width == "month" else d["loss"]
    x = replicate(loss, width)
    gain = three(100 * (1 - x / x[:, baseline : baseline + 1]))
    idx = [names.index(k) for k in SEARCH]
    lo, hi = np.quantile(gain[1:], [0.025, 0.975], axis=0)
    intervals = {}
    for ctrl in ("C", "P5"):
        delta = gain - gain[:, names.index(ctrl) : names.index(ctrl) + 1]
        q = np.quantile(delta[1:], [0.025, 0.975], axis=0)
        result = bounds(gain, names.index(ctrl), idx)
        intervals[ctrl] = (delta[0], q, result)
    for j, name in enumerate(names):
        row = {"method": name, "block": width}
        for i, tag in enumerate(AXES):
            row[tag] = gain[0, j, i]
            row[tag + "_lo"] = lo[j, i]
            row[tag + "_hi"] = hi[j, i]
        for ctrl, (delta, q, (margin, lower, sim, p, critical)) in intervals.items():
            row[ctrl + "_critical"] = critical
            row[ctrl + "_p"] = p[j].max()
            for i, tag in enumerate(AXES):
                key = ctrl + "_" + tag
                row[key + "_diff"] = delta[j, i]
                row[key + "_lo"] = q[0, j, i]
                row[key + "_hi"] = q[1, j, i]
                row[key + "_margin"] = margin[j, i]
                row[key + "_lower"] = lower[j, i]
                row[key + "_sim"] = sim[j, i] if name in SEARCH else ""
                row[key + "_p"] = p[j, i]
        yield row


def select(rows, bounds):
    options = {r["name"]: r for r in rows if r["name"] in SEARCH}
    ci = {r["method"]: r for r in bounds if r["block"] == 168}
    cont = ci["C"]
    threshold = np.array([cont[k] for k in AXES]) * RETENTION
    if threshold.min() <= 0:
        raise ValueError("continuous comparison has no positive reference")

    def floor(k, tag):
        return min(ci[k]["C_" + v + "_" + tag] / threshold[i] for i, v in enumerate(AXES))

    def choose(limit, metric, rule):
        eligible = [k for k, r in options.items() if r["bits"] <= limit]
        passed = [k for k in eligible if floor(k, rule) > 0]
        preference = lambda k: (options[k][metric], options[k]["bits"], k)
        winner = (
            min(passed, key=preference)
            if passed
            else min(eligible, key=lambda k: (-floor(k, rule), *preference(k)))
        )
        return {
            "name": winner,
            "eligible": len(passed),
            "fallback": not passed,
            "metric": metric,
            "limit": limit,
            "normalized_minimum": floor(winner, rule),
        }

    return {
        "least": choose(8, "shared", "margin"),
        "smaller": choose(4, "shared", "margin"),
        "wire": choose(8, "wire", "margin"),
        "strict": choose(8, "shared", "sim"),
        "raw": choose(8, "raw", "margin"),
        "cold": choose(8, "total", "margin"),
    }


def analyze(group):
    d = pool(group)
    folder = ROOT / group
    rows = list(score_rows(d, None))
    monthly = [dict(period=m, **r) for j, m in enumerate(d["months"]) for r in score_rows(d, j)]
    cal = d["cal"].sum(0)
    bins = [
        {
            "name": key,
            "axis": axis,
            "bin": i,
            "n": int(v[0]),
            "prob_sum": v[1],
            "events": int(v[2]),
        }
        for j, key in enumerate(d["names"])
        for t, axis in enumerate(AXES[:2])
        for i, v in enumerate(cal[j, t])
    ]
    write(folder / "scores.csv", rows)
    write(folder / "monthly.csv", monthly)
    write(folder / "bins.csv", bins)
    write(folder / "timing.csv", d["timings"])
    bounds = []
    for k in (168, 24, 72, "month"):
        bounds.extend(uncertainty(d, k))
        print(group, k, resource.getrusage(0).ru_maxrss, flush=True)
    write(folder / "bounds.csv", bounds)
    if group == "client":
        frozen = select(rows, bounds)
        (ROOT / "rule.json").write_text(json.dumps(frozen, indent=2))
        print(frozen)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        analyze(sys.argv[1])
