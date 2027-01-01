"""Low-dimensional word-order probe, fitted exclusively on producer markets."""

from __future__ import annotations
import sys, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from threadpoolctl import threadpool_limits
import numpy as np
from context.learn import producers, interval
from grammar import trajectory
from grammar.order import gather, names, source
from engine.market import save
from cohort.panel import periods, store, lexicon, specs
from development.source import historical
from language.lexicon import Lexicon


def run(group, m):
    dest = store(group) / m / "slope.npz"
    if dest.exists():
        return

    def stream(s):
        if group == "early":
            return historical(group, m, s, "vocab")[0]
        return source(group, m, s)

    lex = Lexicon() if m == "blind" else lexicon(group, m)
    sem = trajectory.book(
        (stream(s) for s in producers(m)), interval(m, -3), interval(m, -2), lex, specs(group, m)
    )
    train, cuts = gather(group, m, True)
    test, _ = gather(group, m, False, cuts)
    t, row = np.unique(test["t"], return_inverse=True)
    assets = names(group)

    def panel(x):
        out = np.full((len(t), len(assets)), np.nan)
        out[row, test["j"]] = x
        return out

    d = dict(t=t, assets=assets, outcome=panel(test["y"]))
    for tag in trajectory.TAGS:
        d["book__" + tag] = sem[tag]
        methods = ["slope", "bag", "shuffle", "last"]
        if tag == "w":
            methods += ["clock32", "variation"]
        for alg in methods:
            key = tag + "_" + alg
            p, w, tr = trajectory.estimate(train, test, sem, tag, alg)
            d["p__" + key] = panel(p)
            d["weights__" + key] = w
            if len(tr):
                d["center__" + key], d["scale__" + key] = tr
    save(dest, **d)
    print("slope", group, m, len(test["t"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="+", choices=["client", "cohort", "early", "blind"])
    p.add_argument("--months", nargs="+")
    a = p.parse_args()
    with threadpool_limits(1):
        for g in a.groups:
            for m in a.months or (["blind"] if g == "blind" else periods(g)):
                run(g, m)
