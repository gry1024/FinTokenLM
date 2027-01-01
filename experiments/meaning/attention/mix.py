"""Complementary test: the recipient chooses one task after seeing the packet."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[3]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
# Cap BLAS threads before importing NumPy.
from meaning.attention.common import GROUPS, HERE, TESTS, months, slots

import numpy as np
from meaning.attention.score import get_clock, load, paired
from meaning.latequery.questions import reader


def extra_scores(g, d):
    with np.load(HERE / "mix.npz") as f:
        periods = f[g + "_periods"]
        count = f[g + "_n"]
        yes = f[g + "_yes"]
        code = f[g + "_code"]
    with np.load(HERE / (g + ".npz")) as f:
        extra = f["extra"]
    obs = d["valid"] & ~d["unknown"]
    joint = np.zeros_like(d["valid"], dtype="u1")
    joint[obs] = code[: obs.sum()]
    if len(extra):
        joint[np.searchsorted(d["stamps"], extra[:, 0]), extra[:, 1]] = code[obs.sum() :]
    month = months(d["stamps"])
    direct = d["scores"]["direct"]
    names = ["table_" + k for k in TESTS] + ["joint"]
    quoted = {label: np.zeros_like(direct) for label in names}
    for j, m in enumerate(periods):
        mask = month == m
        for i, name in enumerate(names):
            table = reader(count[j, i], yes[j, i])
            symbol = direct[mask, :, i] if i < 3 else joint[mask]
            quoted[name][mask] = table[symbol]
    for i, key in enumerate(TESTS):
        tab = quoted[names[i]]
        assert np.array_equal(
            tab[:, :, i][d["valid"]], d["scores"]["calibrated"][:, :, i][d["valid"]]
        )
        price = tab.copy()
        price[:, :, i] = direct[:, :, i]  # Only relative rankings within a task are used.
        quoted["keep_" + key] = price
    return {**d["scores"], **quoted}


def rows(g):
    d = load(g)
    market = d["valid"]
    interval = get_clock(d["stamps"])
    checks = 2 * len(market)
    plans = {
        k: np.stack([slots(p[:, :, j], market) for j in range(3)], 2)
        for k, p in extra_scores(g, d).items()
    }
    for label, p in plans.items():
        diff = plans["W"] - p
        missing = d["unknown"][:, :, None]
        for name, idx in zip((*TESTS, "mean"), ([0], [1], [2], [0, 1, 2])):

            def per_hour(x):
                return x[:, :, idx].sum(1).mean(1)

            hits = per_hour(p * d["result"]).sum()
            upper = hits + per_hour(p * missing).sum()
            value = per_hour(diff * d["result"])
            low = per_hour(np.minimum(0, diff) * missing)
            high = per_hour(np.maximum(0, diff) * missing)
            ci = interval(value, low, high)
            yield dict(
                group=g,
                task=name,
                method=label,
                checks=checks,
                hits_min=hits,
                hits_max=upper,
                rate_min=100 * hits / checks,
                rate_max=100 * upper / checks,
                diff_min=100 * (value + low).sum() / checks,
                diff_max=100 * (value + high).sum() / checks,
                low=ci[0],
                high=ci[1],
            )


def run():
    data = [a for g in GROUPS for a in rows(g)]
    with (HERE / "mix.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        for r in data:
            writer.writerow(
                {
                    k: round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                    for k, v in r.items()
                }
            )
    stats = {g: {} for g in GROUPS}
    for r in data:
        if r["task"] != "mean":
            continue
        scores = dict(
            rate=paired(r["rate_min"], r["rate_max"]),
            delta=paired(r["diff_min"], r["diff_max"]),
            ci=paired(r["low"], r["high"]),
        )
        stats[r["group"]][r["method"]] = scores
        print(r["group"], r["method"], scores)
    (HERE / "mix.json").write_text(json.dumps(stats, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    run()
