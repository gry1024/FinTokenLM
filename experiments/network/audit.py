"""Stand-alone audit of every predeclared paired test. Python and NumPy only."""

from __future__ import annotations

import csv
import gzip
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "results"
NAMES = ("X", "W", "B5", "BW5", "D5", "K5")
PAIRS = (("W", "X"), ("B5", "X"), ("BW5", "B5"), ("B5", "D5"), ("B5", "K5"))


def reduce(group):
    """Optional. Export full-precision hourly losses directly from original probabilities."""
    with np.load(ROOT / group / "hourly.npz") as a:
        n = a["valid"].sum(1)
        y = a["y"]
        metrics = []
        for key in NAMES:
            p = a[key]
            assert np.array_equal(np.isfinite(p), a["valid"])
            e = np.nansum(np.square(p - y), axis=1)
            np.testing.assert_allclose(
                e, a["hourly_loss"][:, a["models"].tolist().index(key)], rtol=0, atol=1e-12
            )
            metrics.append(e)
        with gzip.open(ROOT / group / "paired.csv.gz", "wt", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(("utc_seconds", "active", "events", *NAMES))
            writer.writerows(zip(a["t"], n, y.sum(1), *metrics))


def inspect(group):
    a = np.loadtxt(ROOT / group / "paired.csv.gz", delimiter=",", skiprows=1)
    ix = ((a[:, 0] - a[0, 0]) / 3600).astype(int)
    assert np.all(np.diff(ix) > 0) and np.array_equal(3600 * ix, a[:, 0] - a[0, 0])
    panel = np.zeros((ix[-1] + 1, a.shape[1] - 1))
    panel[ix] = a[:, 1:]
    label = ("n", "events", *NAMES)
    exact = dict(zip(label, panel.sum(0)))
    size = 168
    full, tail = divmod(len(panel), size)
    cs = np.vstack([np.zeros(panel.shape[1]), np.cumsum(np.vstack([panel, panel[:size]]), axis=0)])
    rng = np.random.default_rng(22017 + size)
    sample = rng.integers(len(panel), size=(6000, full + int(tail != 0)), dtype=np.int32)
    j = sample[:, :full]
    # Keep the final partial clock block exactly; do not resample assets independently.
    stats = (cs[j + size] - cs[j]).sum(1)
    if tail:
        k = sample[:, -1]
        stats += cs[k + tail] - cs[k]
    draw = dict(zip(label, stats.T))
    print(group, "n", int(exact["n"]), "events", int(exact["events"]))
    rows = {}
    for key, ref in PAIRS:
        point = (exact[ref] - exact[key]) / exact["n"]
        diff = (draw[ref] - draw[key]) / draw["n"]
        lo, hi = np.quantile(100 * (1 - draw[key] / draw[ref]), [0.025, 0.975])
        p = (1 + np.count_nonzero(np.abs(diff - point) >= abs(point))) / 6001
        rows[group, key, ref] = dict(
            gain=100 * (1 - exact[key] / exact[ref]), low=lo, high=hi, delta=point, p=p
        )
    return rows


def main(export):
    with (ROOT / "comparisons.csv").open() as f:
        refs = {(r["group"], r["model"], r["ref"]): r for r in csv.DictReader(f)}
    observed = {}
    groups = list(dict.fromkeys(k[0] for k in refs))
    for g in groups:
        if export:
            reduce(g)
        observed.update(inspect(g))
    if {"cohort", "early"} <= set(groups):
        family = sorted(
            (k for k in observed if k[0] in ("cohort", "early")), key=lambda k: observed[k]["p"]
        )
        assert len(family) == 10
        floor = 0.0
        for i, key in enumerate(family):
            floor = max(floor, min(1.0, (len(family) - i) * observed[key]["p"]))
            observed[key]["holm"] = floor
    assert set(observed) == set(refs)
    for key, row in observed.items():
        for col, value in row.items():
            np.testing.assert_allclose(value, float(refs[key][col]), atol=1.0e-9, rtol=0.0)
        print(
            *key,
            "%.4f [%.4f, %.4f]" % (row["gain"], row["low"], row["high"]),
            "Holm %.6f" % row["holm"] if "holm" in row else "",
        )
    print("All reported primary point estimates, intervals and tests agree.")


if __name__ == "__main__":
    main("--export" in sys.argv[1:])
