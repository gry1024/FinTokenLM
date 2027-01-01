"""Score joint paths without forcing the true future into the generator.

CRPS is evaluated on the actual ensemble that a user would receive.
A 384-member ensemble combines 128 paths from each of three independent fits.
"""

from __future__ import annotations
from pathlib import Path
import sys, argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import GATE, save
from language.tape import PATH
from study.stats import write, paired, calibration

SEEDS = (47, 131, 509)
FIELDS = ("vol", "return", "count")
RANGE = (0.10, 0.50, 0.90)


def crps(draws, y):
    """Mean |X-y| minus half the mean pairwise distance, including ties."""
    n = draws.shape[1]
    ranks = (2 * np.arange(n) + 1 - n) / n
    return np.mean(np.abs(draws - y[:, None]), axis=1, dtype=float) - np.sort(draws, axis=1) @ ranks / n


def evaluate(draws, truth):
    stats = {}
    for j, label in enumerate(FIELDS):
        size = GATE if j == 0 else 1.0
        x = draws[..., j] / size
        v = truth[:, j] / size
        q = np.quantile(x, RANGE, axis=1)
        stats[label + "_crps"] = crps(x, v)
        stats[label + "_mae"] = np.abs(q[1] - v)
        stats[label + "_q50"] = q[1]
        stats[label + "_width"] = q[2] - q[0]
        stats[label + "_coverage"] = (v >= q[0]) & (v <= q[2])
        stats[label + "_above90"] = v > q[2]
    p = np.mean(draws[..., 0] > GATE, axis=1)
    u = np.mean(draws[..., 1] > 1.0e-5, axis=1)
    d = truth[:, 1] > 1.0e-5
    y = truth[:, 0] / GATE
    excess = crps(np.maximum(draws[..., 0] / GATE, 1), np.maximum(y, 1))
    stats.update(p=p, up=u, brier=(p - (y > 1)) ** 2, direction=(u - d) ** 2, tail=excess)
    return stats


def entries(arm, season, seeds, draws, aux=1.0, every=3600):
    tag = ("-w" + str(float(aux)).rstrip("0").rstrip(".")) if aux != 1.0 else ""
    records = []
    for seed in seeds:
        path = PATH / "generated" / f"{arm}-{seed}{tag}-{season}-{every}-{draws}.npz"
        with np.load(path) as z:
            records.append(dict(z))
    return records


def combined(arm, season, seeds, draws, aux=1.0, every=3600):
    recs = entries(arm, season, seeds, draws, aux, every)
    a = len(recs[0]["sym"])
    y = recs[0]["y"]
    t = recs[0]["t"][: len(y) // a]
    metrics = {}
    for start in range(0, len(y), 1024):
        k = slice(start, start + 1024)
        samples = np.concatenate([d["samples"][k] for d in recs], axis=1)
        z = evaluate(samples, y[k])
        for name, v in z.items():
            metrics.setdefault(name, []).append(v)
    data = {k: np.concatenate(v).reshape(a, len(t)).T for k, v in metrics.items()}
    data["word_match"] = (
        np.mean([d["word_prob"] for d in recs], axis=0).reshape(a, len(t), 13).transpose(1, 0, 2)
    )
    return t, recs[0]["sym"], y.reshape(a, len(t), 3).transpose(1, 0, 2), data


def run(season="nov", seeds=SEEDS, draws=128, dest=None, aux=1.0, every=3600):
    report = {}
    data = {}
    models = {}
    for name in ("word", "base"):
        t, s, y, v = combined(name, season, seeds, draws, aux, every)
        models[name] = v
        report[name] = {k: b.mean((0, 1)) for k, b in v.items()}
        report[name]["calibration"] = calibration(v["p"], y[:, :, 0] / GATE)
        for k, b in v.items():
            data[name + "_" + k] = b.astype("f")
        print(
            name,
            "n",
            len(t) * len(s),
            [
                (k, round(float(report[name][k]), 7))
                for k in (
                    "brier",
                    "vol_crps",
                    "tail",
                    "p",
                    "direction",
                    "count_crps",
                    "return_crps",
                    "vol_coverage",
                )
            ],
            flush=True,
        )
    report["all"] = dict(
        n=t.size * s.size,
        origins=t.size,
        seeds=list(seeds),
        paths=draws * len(seeds),
        observed=float((y[..., 0] > GATE).mean()),
        up_obs=float((y[..., 1] > 1.0e-5).mean()),
    )
    keys = ["brier", "vol_crps", "direction", "tail", "count_crps", "return_crps"]
    comparisons = {k: paired(models["word"][k], models["base"][k], t, step=every) for k in keys}
    comparisons["direction_coin"] = paired(
        models["word"]["direction"], np.full(y.shape[:2], 0.25), t, step=every
    )
    report["pairs"] = comparisons
    for k, z in comparisons.items():
        print(
            k, round(z["percent"], 4), np.round(z["blocks"]["168"]["percent"], 3), z["wins"], flush=True
        )
    path = dest or PATH / "score"
    suffix = "" if aux == 1 else "-no-hour"
    write(path / (season + "-ar" + suffix + ".json"), report)
    save(path / (season + "-ar" + suffix + ".npz"), t=t, symbols=s, actual=y, **data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--season", default="nov")
    p.add_argument("--out", type=Path)
    p.add_argument("--seeds", nargs="+", default=SEEDS, type=int)
    p.add_argument("--draws", type=int, default=128)
    p.add_argument("--period", type=int, default=3600)
    p.add_argument("--aux", type=float, default=1.0)
    a = p.parse_args()
    run(a.season, a.seeds, a.draws, a.out, a.aux, a.period)
