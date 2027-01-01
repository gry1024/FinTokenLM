"""Loss-only recomputation. No market files or fitted models required."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = [("tree+w1", "tree"), ("tree+w3", "tree+w1")]
OTHER = [
    ("tree+w3", "tree"),
    ("tree+w3", "tree+bag3"),
    *(("tree+w" + k, "tree+" + tag + k) for k in ("1", "3") for tag in ("shape", "vol", "h")),
    ("logit+w1", "logit"),
    ("linear", "logit"),
    ("tree", "rv"),
    ("tree", "linear"),
    ("tree", "logit"),
    ("x1+w1", "x1"),
    ("x3+w3", "x3"),
    ("x3", "x1"),
    ("x3", "tree"),
    ("ipdw", "ipd"),
    ("ipdw", "shape"),
    ("ipdw", "x"),
    ("ipdw", "logit"),
    ("ipdw", "tree"),
    ("ipdw", "tree+w3"),
    ("xw", "x"),
    ("x", "x3"),
    ("x", "tree"),
    ("x", "logit"),
    ("candle", "tree"),
]


def weights(n, block, size, seed=3017):
    """Circular synchronized blocks. Keep exactly n draws when n % block != 0."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (size, (n + block - 1) // block))
    out = np.zeros((size, n), "i2")
    for j in range(block):
        steps = 1 + (n - 1 - j) // block
        np.add.at(out, (np.arange(size)[:, None], (idx[:, :steps] + j) % n), 1)
    return out


def ci(x):
    return np.quantile(x, [0.025, 0.975], axis=0)


def holm(p):
    i = np.argsort(p)
    ordered = np.array(p)[i] * np.arange(len(p), 0, -1)
    return np.maximum.accumulate(np.minimum(ordered, 1.0))[np.argsort(i)]


def analyse(data):
    months = np.array(data["months"])
    n = len(months)
    labels = list(data["names"])
    pos = (
        np.searchsorted(
            months.astype("datetime64[M]").astype("datetime64[D]").astype("i8"),
            data["day"],
            side="right",
        )
        - 1
    )
    count_m = np.bincount(pos, weights=data["n"])
    count = int(count_m.sum())
    loss = np.zeros((n, len(labels)))
    np.add.at(loss, pos, data["loss"])
    score = loss.sum(0) / count
    idx = weights(n, 2, 50000)
    means = (idx @ loss) / (idx @ count_m)[:, None]
    days = int(data["day"][-1] - data["day"][0]) + 1
    index = weights(days, 7, 10000)[:, data["day"] - data["day"][0]]
    week = (index @ data["loss"]) / (index @ data["n"].astype("d"))[:, None]
    flip = 1 - 2 * ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1)
    summary = dict(
        n=count,
        hits=int(data["hits"].sum()),
        train=data["train"],
        monthly=count_m.astype(int),
        month=months,
        fit=aggregate(data["fit"]),
        size=aggregate(data["size"]),
        cost=float(np.median(data["predict"])),
        models={},
        pairs={},
    )
    absolute = ci(means)
    for k, label in enumerate(labels):
        summary["models"][label] = dict(
            brier=score[k], ci=absolute[:, k], mean=data["forecast"][:, k].sum() / count
        )
    for model, ref in MAIN + OTHER:
        if model not in labels or ref not in labels:
            continue
        m, r = labels.index(model), labels.index(ref)
        d = loss[:, r] - loss[:, m]
        delta = score[r] - score[m]
        flips = (flip @ d >= d.sum() - 1e-11).mean()
        omit = (d.sum() - d) / (count - count_m)
        summary["pairs"][model + "|" + ref] = dict(
            model=model,
            ref=ref,
            absolute=delta,
            relative=delta / score[r],
            ci=ci(means[:, r] - means[:, m]),
            week=ci(week[:, r] - week[:, m]),
            months_won=int((d > 0).sum()),
            monthly=d / count_m,
            loo=[omit.min(), omit.max()],
            p=flips,
        )
    return summary


def aggregate(values):
    data = [json.loads(str(v)) for v in values]
    return {k: float(np.median([v[k] for v in data])) for k in data[0]}


def serial(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v))


def brief(z):
    print(z["n"], z["hits"])
    for k, v in sorted(z["models"].items(), key=lambda kv: kv[1]["brier"]):
        print("%-16s %.7f mean=%.5f" % (k, v["brier"], v["mean"]))
    for k, v in z["pairs"].items():
        print(
            "%-23s %+6.0f [%+6.0f,%+6.0f] p=%6.4f win=%d"
            % (k, v["absolute"] * 1e6, *(np.asarray(v["ci"]) * 1e6), v["p"], v["months_won"])
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*")
    parser.add_argument("--out", default="summary.json")
    arg = parser.parse_args()
    out = {}
    for name in arg.files or ["client", "cohort", "early"]:
        with np.load(HERE / (name + ".npz")) as d:
            out[name] = analyse(d)
            print(name)
            brief(out[name])
    if {"cohort", "early"} <= set(out):
        tests = [out[panel]["pairs"][a + "|" + b] for panel in ("cohort", "early") for a, b in MAIN]
        for x, v in zip(tests, holm([x["p"] for x in tests])):
            x["holm"] = float(v)
    (HERE / arg.out).write_text(
        json.dumps(out, ensure_ascii=False, default=serial, separators=(",", ":"), allow_nan=False)
        + "\n"
    )
