"""Run the frozen R,H,W hierarchy on recipients with unequal trading histories."""

from __future__ import annotations
import sys, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from threadpoolctl import threadpool_limits
from context.learn import producers, interval
from grammar import conditional_table as ct
from grammar.order import source
from cohort.observations import Panel
from cohort.panel import periods, store


def run(group, m):
    if (store(group) / m / "hierarchy.npz").exists():
        return
    panel = Panel(group, m)
    train = ct.panel(
        (source(group, m, s) for s in producers(m)),
        interval(m, -2),
        interval(m, 0),
        300,
        panel.lex,
        panel.specs,
    )
    model = ct.fit(train)
    batch = {}
    for name, raw, ix, t in panel.observations:
        d = ct.issue(raw, int(t[0]), int(t[-1]) + 3900, 3600, panel.lex, panel.specs)
        data = ct.predict(d, model, seed=70023 + int(panel.assets.index(name)))
        if not np.array_equal(data["t"], t):
            raise ValueError(name)
        scores = dict(
            outcome=data["y"],
            r=data["codes"]["r"],
            h=data["codes"]["h"],
            w=data["codes"]["w"],
            n=data["n"]["r+h+w"],
        )
        scores.update({"p__" + k: v for k, v in data["p"].items()})
        for k, v in scores.items():
            batch.setdefault(k, []).append(v)
    panel.dump("hierarchy", {k: np.concatenate(v) for k, v in batch.items()})
    print("R,H,W", group, m, panel.n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=["client", "cohort", "early"])
    p.add_argument("--months", nargs="+")
    a = p.parse_args()
    with threadpool_limits(2):
        for m in a.months or periods(a.group):
            run(a.group, m)
