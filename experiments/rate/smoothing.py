"""Exploratory stress test. Smooth neighboring ordered side intercepts equally for all readers."""

import resource
import sys
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from rate.channels import compact_coordinate, fields, odds, protocol, sufficient
from rate.data import ROOT, load, paths, periods, save
from rate.decision import GROUPS, read
from rate.evaluate import decode, score, send, write
from rate.study import AXES, RETENTION, replicate, three

STRENGTHS = (1, 16, 128)
METHODS = ("none", "C", "S22", "P4", "P5", "F44", "S23", "S32", "S33")
PENALTY = np.diff(np.eye(32), axis=0)
PENALTY = PENALTY.T @ PENALTY


def estimate(level, p, y, w, strength, local=False):
    """One common nonnegative slope; intercepts penalized on their original logit scale."""
    s = level.ravel().astype(int)
    weight = w.ravel()
    x = odds(p).ravel()
    target = y.ravel()
    n = np.bincount(s, weight, minlength=32)
    mean = np.bincount(s, weight * x, minlength=32) / n.clip(1)
    emp = odds((np.bincount(s, weight * target, minlength=32) + 0.5) / (n + 1))
    init = np.r_[emp - mean, 1.0]
    v = expit(init[s] + x)
    var = weight * v * (1 - v)
    reg = strength * PENALTY
    scale = np.sqrt(1 + np.r_[np.diag(reg) + np.bincount(s, var, minlength=32), var @ (x * x)])

    def objective(z):
        t = z / scale
        logits = t[s] + t[32] * x
        e = weight * (expit(logits) - target)
        loss = weight @ (np.logaddexp(0, logits) - target * logits)
        smooth = reg @ t[:32]
        delta = t[32] - 1.0
        grad = np.r_[np.bincount(s, e, minlength=32) + smooth, x @ e + delta]
        return loss + 0.5 * (t[:32] @ smooth + delta * delta), grad / scale

    result = minimize(
        objective,
        init * scale,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] * 32 + [(0, None)],
        options={"ftol": 1e-12, "maxiter": 400},
    )
    if not result.success:
        raise ArithmeticError(result.message)
    beta = result.x / scale
    if local:
        return expit(beta[:32])
    return beta


def coordinate(x, key, enc):
    if key == "none":
        return np.zeros((2, len(x["p"])), dtype="u1"), 1
    r, c = map(int, key[1:]) if not key.startswith("P") else (3, 3 if key == "P5" else 2)
    return fields(send(x, key, r, c, enc), c, key.startswith("P")), max(1 << r, 1 << c)


def fit(src):
    path = src / "smooth.npz"
    if path.exists():
        return load(path)
    v = load(src / "vocab.npz")
    d = load(src / "cal.npz")
    spec = load(src / "quantizers.npz")
    out = {}
    for key in METHODS:
        if key != "C":
            enc = {} if key == "none" else protocol(spec, key)[0]
            w0, size = coordinate(v, key, enc)
            w1, _ = coordinate(d, key, enc)
        for j in (0, 1):
            if key == "C":
                s = d["side"][:, j]
                y = d["y"][:, j]
                n = np.ones_like(y)
                p = d["p"][:, j].astype("f").astype(float)
            else:
                y, n = sufficient(d["side"][:, j], w1[j], d["y"][:, j], size)
                s = np.broadcast_to(np.arange(32)[:, None], y.shape)
                if key == "none":
                    p = np.full(y.shape, 0.5)
                elif key == "F44":
                    p = np.broadcast_to(compact_coordinate(4), y.shape)
                else:
                    p, _ = sufficient(v["side"][:, j], w0[j], v["p"][:, j], size)
            for alpha in STRENGTHS:
                b = estimate(s, p, y, n, alpha, key == "none")
                out[f"{key}.{j}.{alpha}"] = (
                    b if key in ("C", "none") else expit(b[s] + b[-1] * odds(p))
                )
    save(path, **out)
    return out


def receive(src, z):
    table = fit(src)
    spec = load(src / "quantizers.npz")
    s = z["side"]
    for key in METHODS:
        if key not in ("none", "C"):
            code, _ = coordinate(z, key, protocol(spec, key)[0])
        for a in STRENGTHS:
            parts = []
            for j in (0, 1):
                t = table[f"{key}.{j}.{a}"]
                if key == "none":
                    pred = t[s[:, j]]
                elif key == "C":
                    p = z["p"][:, j].astype("f").astype(float)
                    pred = expit(t[s[:, j]] + t[-1] * odds(p))
                else:
                    pred = t[s[:, j], code[j]]
                parts.append(pred)
            yield (a, key), np.column_stack(parts)


def rare(g, m, src, z, u):
    """Unplanned diagnostic; isolate the very small R cells that caused false positives."""
    spec = load(src / "quantizers.npz")
    cal = load(src / "cal.npz")
    s = z["side"]
    p = z["p"].astype("f").astype(float)
    y = z["y"][:, 0]
    old = decode(s, "C", 32, 32, p, protocol(spec, "C")[1])[:, 0]
    key = (16, "C")
    new = u[key][:, 0]
    thin = p[:, 0] < compact_coordinate(4)[0]
    for r in np.unique(s[:, 0]):
        v = cal["side"][:, 0] == r
        local = s[:, 0] == r
        k = local & thin & (old > 0.2)

        def med(x, k=k):
            return np.median(x[k]) if k.any() else ""

        yield {
            "group": g,
            "month": m,
            "state": int(r),
            "cal_rows": int(v.sum()),
            "cal_events": int(cal["y"][v, 0].sum()),
            "test_rows": int(local.sum()),
            "test_events": int(y[local].sum()),
            "raw_low_over_20": int(k.sum()),
            "events_over_20": int(y[k].sum()),
            "p_before": med(p[:, 0]),
            "C": med(old),
            "C_smooth": med(new),
            "P5_smooth": med(u[16, "P5"][:, 0]),
            "all_C_loss": np.square(old[local] - y[local]).sum(),
            "all_C_smooth_loss": np.square(new[local] - y[local]).sum(),
        }


def once(group):
    ids = [(a, k) for a in STRENGTHS for k in METHODS]
    results = []
    bins = []
    timeline = []
    tail = []
    n = 0
    for m in periods(group):
        then = process_time()
        src, path = paths(group, m)
        z = load(path / "evaluation.npz")
        u = dict(receive(src, z))
        tail += list(rare(group, m, src, z, u))
        n += len(z["y"])
        timeline.append(z["t"])
        pairs = [score(u[a, k], z["y"], z["valid"], u[a, "C"]) for a, k in ids]
        results.append(np.stack([v[0] for v in pairs], axis=1))
        bins.append(np.stack([v[1] for v in pairs]))
        print(
            group, m, round(process_time() - then, 2), resource.getrusage(0).ru_maxrss, flush=True
        )
    times = np.concatenate(timeline)
    ix = (times - times[0]) // 3600
    by_hour = np.concatenate(results)
    den = len(times)
    loss = np.zeros((ix[-1] + 1, len(ids), 2))
    loss[ix] = by_hour[:, :, :, 0]
    draws = replicate(loss, 168)
    totals = by_hour.sum(0)
    calibration = np.sum(bins, axis=0)
    original = {r["name"]: r for r in read(group, "scores")}
    rows = []
    for j, (a, key) in enumerate(ids):
        c = ids.index((a, "C"))
        base = draws[:, ids.index((a, "none"))]
        v = three(100 * (1 - draws[:, j] / base))
        ref = three(100 * (1 - draws[:, c] / base))
        diff = v - ref
        delta = v - RETENTION * ref
        row = {"group": group, "name": key, "penalty": a, "n": n}
        for b, axis in enumerate(AXES):
            row[axis] = v[0, b]
            row[axis + "_diff_C"] = diff[0, b]
            low, high = np.quantile(diff[1:, b], [0.025, 0.975])
            row[axis + "_lo_C"] = low
            row[axis + "_hi_C"] = high
            row[axis + "_margin"] = delta[0, b]
            row[axis + "_margin_lo"] = np.quantile(delta[1:, b], 0.025)
            if b < 2:
                scores = totals[j, b]
                binsum = calibration[j, b]
                row[axis + "_brier"] = scores[0] / n
                row[axis + "_ece"] = np.abs(binsum[:, 1] - binsum[:, 2]).sum() / n
                row[axis + "_top3"] = scores[3] / den
                row[axis + "_nll"] = scores[1] / n
                row[axis + "_old_scale"] = 100 * (
                    1 - scores[0] / (n * float(original["none"][axis + "_brier"]))
                )
        rows.append(row)
    return rows, tail


if __name__ == "__main__":
    with threadpool_limits(1):
        data = [once(g) for g in GROUPS]
        write(ROOT / "smooth.csv", [x for rows, _ in data for x in rows])
        write(ROOT / "sparse.csv", [x for _, rows in data for x in rows])
