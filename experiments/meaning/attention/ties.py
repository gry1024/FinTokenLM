"""Additive diagnosis, not an equal-width alternative: let the task score break W ties."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[3]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
# Cap BLAS threads before importing NumPy.
from meaning.attention.common import GROUPS, HERE, TESTS, slots

import numpy as np
from meaning.attention.score import get_clock, load, score_one


def rows(g):
    data = load(g)
    valid = data["valid"]
    interval = get_clock(data["stamps"])
    for j, key in enumerate(TESTS):
        p = data["scores"]["W"][:, :, j]
        k = data["scores"]["direct"][:, :, j]
        keep = slots(p, valid)
        only_ties = slots(32 * p + k, valid)
        direct = slots(k, valid)
        boundary = ((keep > 0) & (keep < 1)).any(1)
        changed = np.any(keep != only_ties, 1)
        all_gain = score_one(
            {"W": direct, "full": keep, "rest": only_ties},
            data["result"][:, :, j],
            data["unknown"],
            data["thin"],
            interval,
        )
        recovered = score_one(
            {"W": only_ties, "ties": keep},
            data["result"][:, :, j],
            data["unknown"],
            data["thin"],
            interval,
        )
        assert np.all(~changed | boundary)
        for kind, stats in (("full", all_gain), ("ties", recovered), ("rest", all_gain)):
            row = stats[kind]
            yield dict(
                group=g,
                task=key,
                component=kind,
                hours=len(valid),
                tied_hours=int(boundary.sum()),
                changed_hours=int(changed.sum()),
                **{k: row[k] for k in ("diff_min", "diff_max", "low", "high")},
            )


if __name__ == "__main__":
    lines = [row for g in GROUPS for row in rows(g)]
    with (HERE / "ties.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]))
        writer.writeheader()
        for r in lines:
            writer.writerow(
                {
                    k: round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                    for k, v in r.items()
                }
            )
