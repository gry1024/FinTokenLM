"""Post-screen mechanism check. Continuous forecasts can change links without sending a word."""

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
from dispatch import coding

from rate.channels import compact_coordinate, fields, odds, protocol, sufficient
from rate.data import ROOT, load, paths, periods, save
from rate.decision import GROUPS, read
from rate.evaluate import decode, score, send, write
from rate.study import AXES, replicate, three

# No knot optimization. Piecewise-linear, monotone, continuous on the logit scale.
KNOTS = np.array([-7.0, -4.0, -2.0, 0.0, 2.0, 4.0, 7.0])
NAMES = ("C", "P5", "C4clip", "C8clip", "Cspline", "P5spline")


def basis(p):
    x = odds(p).ravel()[:, None]
    low = np.r_[-np.inf, KNOTS]
    high = np.r_[KNOTS, np.inf]
    # Anchoring at zero makes the sum of columns the original logit.
    return np.clip(x, low, high) - np.clip(0.0, low, high)


def spline(level, p, y, count=None):
    """Analog of dispatch.coding.continuous. All eight shared slopes are nonnegative."""
    s = level.ravel().astype(int)
    x = basis(p)
    w = np.ones(len(x)) if count is None else count.ravel()
    y = y.ravel().astype(float)
    n = np.bincount(s, w, minlength=32)
    mu = np.stack([np.bincount(s, w * col, minlength=32) / n.clip(1) for col in x.T], axis=1)
    x -= mu[s]
    p0 = odds((np.bincount(s, w * y, minlength=32) + 0.5) / (n + 1.0))
    init = np.r_[p0, np.ones(x.shape[1])]
    fitted = expit(p0[s] + x.sum(1))
    var = w * fitted * (1 - fitted)
    scale = np.sqrt(1 + np.r_[np.bincount(s, var, minlength=32), var @ (x * x)])

    def objective(z):
        par = z / scale
        u = par[s] + x @ par[32:]
        e = w * (expit(u) - y)
        d = par - init
        loss = w @ (np.logaddexp(0, u) - y * u) + 0.5 * (d @ d)
        grad = np.r_[np.bincount(s, e, minlength=32), x.T @ e] + d
        return loss, grad / scale

    result = minimize(
        objective,
        init * scale,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] * 32 + [(0, None)] * x.shape[1],
        options={"ftol": 1e-11, "maxiter": 350},
    )
    if not result.success:
        raise ArithmeticError(result.message)
    b = result.x / scale
    return np.r_[b[:32] - mu @ b[32:], b[32:]]


def clip(p, k):
    a = compact_coordinate(k)[0]
    return np.clip(p, a, 1 - a)


def trained(src):
    """Only the original three issuer months. No outcomes from the destination."""
    path = src / "links.npz"
    if path.exists():
        return load(path)
    q = load(src / "quantizers.npz")
    models = {}
    v = load(src / "vocab.npz")
    d = load(src / "cal.npz")
    enc, _, _ = protocol(q, "P5")
    w0 = fields(send(v, "P5", 3, 3, enc), 3, True)
    w1 = fields(send(d, "P5", 3, 3, enc), 3, True)
    for j in (0, 1):
        side = d["side"][:, j]
        p = d["p"][:, j].astype("f").astype(float)
        y = d["y"][:, j]
        for width in (4, 8):
            k = f"C{width}clip.{j}"
            models[k] = coding.continuous(side, clip(p, width), y)
        models[f"Cspline.{j}"] = spline(side, p, y)
        proto, _ = sufficient(v["side"][:, j], w0[j], v["p"][:, j], 8)
        freq, n = sufficient(side, w1[j], y, 8)
        grid = np.broadcast_to(np.arange(32)[:, None], freq.shape)
        b = spline(grid, proto, freq, n)
        models[f"P5spline.{j}"] = expit(b[grid] + (basis(proto) @ b[32:]).reshape(grid.shape))
    save(path, **models)
    return models


def predict(src, v):
    q = load(src / "quantizers.npz")
    meta = trained(src)
    enc, reader, _ = protocol(q, "P5")
    body = send(v, "P5", 3, 3, enc)
    s = v["side"]
    result = {"P5": decode(s, "P5", 3, 3, body, reader)}
    reader = [{"table": meta[f"P5spline.{j}"]} for j in (0, 1)]
    result["P5spline"] = decode(s, "P5", 3, 3, body, reader)
    z = v["p"].astype("f").astype(float)
    result["C"] = decode(s, "C", 32, 32, z, protocol(q, "C")[1])
    for k in (4, 8):
        key = f"C{k}clip"
        readers = [{"coef": meta[f"{key}.{j}"]} for j in (0, 1)]
        result[key] = decode(s, "C", 32, 32, clip(z, k), readers)
    cols = []
    for j in (0, 1):
        b = meta[f"Cspline.{j}"]
        cols.append(expit(b[s[:, j]] + basis(z[:, j]) @ b[32:]))
    result["Cspline"] = np.column_stack(cols)
    return result


def evaluate(g):
    path = ROOT / g
    bins = []
    metrics = []
    t = []
    n = 0
    tail = np.zeros((2, 2))
    changes = []
    for m in periods(g):
        begin = process_time()
        src, folder = paths(g, m)
        d = load(folder / "evaluation.npz")
        methods = predict(src, d)
        block = []
        cal = []
        t.append(d["t"])
        n += len(d["y"])
        for i, width in enumerate((4, 8)):
            tail[i] += (clip(d["p"], width) != d["p"]).sum(0)
        for name in NAMES:
            rows, stat = score(methods[name], d["y"], d["valid"], methods["C"])
            block.append(rows)
            cal.append(stat)
        v = load(folder / "metrics.npz")
        base = v["results"][v["methods"].tolist().index("none")]
        metrics.append(np.stack([base, *block], axis=1))
        bins.append(np.stack(cal))
        print(g, m, round(process_time() - begin, 2), resource.getrusage(0).ru_maxrss, flush=True)
    times = np.concatenate(t)
    ix = (times - times[0]) // 3600
    x = np.concatenate(metrics)
    timeline = np.zeros((ix[-1] + 1, x.shape[1], 2))
    timeline[ix] = x[:, :, :, 0]
    fields = x.sum(0)
    calibration = np.sum(bins, 0)
    draws = replicate(timeline, 168)
    gain = three(100 * (1 - draws[:, 1:] / draws[:, :1]))
    original = {r["name"]: r for r in read(g, "scores")}
    report = []
    for j, name in enumerate(NAMES):
        ci = gain[:, j]
        if name in ("C", "P5") and abs(float(original[name]["mean"]) - ci[0, 2]) > 1e-8:
            raise ArithmeticError("mean disagrees with dispatch")
        item = {"group": g, "name": name, "rows": n}
        for i, tag in enumerate(AXES):
            item[tag] = ci[0, i]
            if i < 2:
                ref = fields[j + 1, i]
                item[tag + "_nll"] = ref[1] / n
                item[tag + "_ece"] = (
                    np.abs(calibration[j, i, :, 1] - calibration[j, i, :, 2]).sum() / n
                )
                item[tag + "_top3"] = ref[3] / len(ix)
                item[tag + "_clipped"] = (
                    tail[(0 if name == "C4clip" else 1), i] / n if name.endswith("clip") else ""
                )
        report.append(item)
    pairs = [
        ("P5", "C"),
        ("Cspline", "C"),
        ("P5spline", "P5"),
        ("C4clip", "C"),
        ("C8clip", "C"),
        ("P5", "Cspline"),
        ("P5spline", "Cspline"),
    ]
    for key, control in pairs:
        for k, tag in enumerate(AXES):
            delta = gain[:, NAMES.index(key), k] - gain[:, NAMES.index(control), k]
            lo, hi = np.quantile(delta[1:], [0.025, 0.975])
            changes.append(
                {
                    "group": g,
                    "method": key,
                    "control": control,
                    "metric": tag,
                    "gain_diff": delta[0],
                    "lower": lo,
                    "upper": hi,
                }
            )
    write(path / "tails.csv", report)
    write(path / "link_differences.csv", changes)
    return report, changes


if __name__ == "__main__":
    with threadpool_limits(1):
        data = [evaluate(g) for g in GROUPS]
        write(ROOT / "tails.csv", [x for items, _ in data for x in items])
        write(ROOT / "link_differences.csv", [x for _, items in data for x in items])
