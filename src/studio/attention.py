"""Offline desk replays. Keep only the four messages and outcomes for each desk-hour.

Each decoder table is obtained from the learning records. No labels are used to rank the
markets. Tick order and source numbering are identical to meaning/attention.
"""

from pathlib import Path
import argparse, sys, json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from meaning.attention.score import (
    ARMS,
    HERE,
    load,
    GROUPS,
    slots,
    FIELDS,
    TESTS,
    released,
    tables,
    months,
)
from studio.archive import emit, typed
import numpy as np


def saved(group, stats):
    d = load(group)
    s = stats[group]
    ts = d["stamps"]
    mm, month = np.unique(months(ts), return_inverse=True)
    tab = []
    for m in mm:
        original = released() if group == "blind" else tables(m)
        tab.append([np.rint(original[a][:, FIELDS] * 1e4).astype("u2") for a in ARMS])
    probabilities = np.asarray(tab)
    n, h = d["valid"].shape
    y = d["result"].astype("u1")
    for ix, a in enumerate(ARMS):
        # Check both the probabilities the page will see and the exact tie convention.
        p = probabilities[month.reshape(-1, 1), ix, d["word"][:, :, ix]]
        assert np.array_equal(p[d["valid"]], d["prices"][a][d["valid"]])
        for j, key in enumerate(TESTS):
            weights = slots(p[:, :, j], d["valid"])
            low = 100 * (weights * y[:, :, j]).sum() / (2 * n)
            high = low + 100 * (weights * d["unknown"]).sum() / (2 * n)
            expected = s["tasks"][key]["arms"][a]["rate"]
            assert np.allclose([low, high], expected, atol=1e-6)
    obs = np.where(d["valid"], (y * np.array([1, 2, 4])).sum(2), 16).astype("u1")
    obs[d["unknown"]] = 8
    return dict(
        assets=d["names"],
        codes=list(ARMS),
        t=ts.tolist(),
        labels=typed(obs),
        word=typed(d["word"].astype("u1")),
        month=month.tolist(),
        tables=probabilities.tolist(),
        stats=s,
        mix=json.loads((HERE / "mix.json").read_bytes())[group],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live-only", action="store_true")
    a = p.parse_args()
    if not a.live_only:
        source = json.loads((HERE / "summary.json").read_bytes())
        for group in GROUPS:
            print(group, emit("seats/" + group, saved(group, source)), flush=True)
    f = HERE.parent / "shortlist/report.json"
    if f.exists():
        d = json.loads(f.read_bytes())
        print("live", emit("seats/live", d))
