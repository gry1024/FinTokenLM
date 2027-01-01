"""Fit three alternative single-task archives and one joint 2+2+1-bit code."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[3]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
# Cap BLAS threads before importing NumPy.
from meaning.attention.common import FIELDS, GROUPS, HERE, LQ, ROOT, base, months

import numpy as np
from cohort import panel
from engine.market import BASE, SOURCE
from language.dataset import one
from language.lexicon import Lexicon
from language.tape import labels
from meaning.attention.build import query, round5
from meaning.revision.learn import ORIGIN, design, old_prob, source, targets


def fit(g, m, lex):
    lo, hi = panel.date(m, -2), panel.date(m)
    probs = []
    outcomes = []
    for sym in SOURCE if g == "blind" else BASE:
        if g == "blind":
            z = one("dev", sym)
            t = z["t"]
            j = np.flatnonzero((t >= lo) & (t + 3900 <= hi))
            x = z["x"][j]
            y = labels(z["a"], j)[0][:, FIELDS]
        else:
            b, t, u = source(g, m, sym)
            j = np.flatnonzero((t >= lo) & (t + 3900 <= hi))
            x, _ = design(b, t, u, j)
            y = targets(b, u, j)[:, FIELDS]
        _, p = old_prob(x, lex)
        probs.append(np.rint(10000 * p[:, FIELDS]).astype("u2"))
        outcomes.append(y.astype("u1"))
    d = np.vstack(probs)
    results = np.vstack(outcomes)
    cuts = np.quantile(d, [0.50, 0.75, 0.875], axis=0, method="inverted_cdf")
    ids = np.column_stack([round5(d), product(d, cuts)])
    n = np.stack([np.bincount(k, minlength=32) for k in ids.T]).astype("i4")
    yes = np.stack(
        [np.stack([np.bincount(k, v, minlength=32) for v in results.T], 1) for k in ids.T]
    ).astype("i4")
    return n, yes, cuts


def product(prob, cuts):
    levels = (prob[:, :, None] > cuts.T).sum(2)
    return (8 * levels[:, 0] + 2 * levels[:, 1] + (levels[:, 2] > 2)).astype("u1")


def collect(g):
    names, t, index, *_ = base(g)
    with np.load(HERE / (g + ".npz")) as f:
        periods = f["periods"]
        extra = f["extra"]
        jump = f["jump"]
        flags = f["flags"]
    with np.load(LQ / "reuse" / (g + ".npz")) as f:
        n = np.concatenate([f["direct_n"], jump[:, 0:1]], axis=1)
        yes = np.concatenate([f["cal"], jump[:, 1:2]], axis=1)
    with np.load(LQ / ("direct_" + g + ".npz")) as f:
        initial = np.vstack((f["codes"], round5(extra[:, 6:8])))
    direct = np.column_stack([initial, flags & 31])
    prob = np.zeros((len(t) + len(extra), 3), "u2")
    if g == "blind":
        with np.load(ROOT / "cost/teacher.npz") as f:
            prob[:] = f["probabilities"].reshape(-1, 22)[:, np.array(FIELDS) - 44]
    elif len(extra):
        prob[len(t) :] = extra[:, 6:9]
    mon = months(np.r_[t, extra[:, 0]])
    records = []
    codes = np.zeros(len(mon), "u1")
    for k, m in enumerate(periods):
        lex = Lexicon() if g == "blind" else panel.lexicon(ORIGIN[g], m)
        count, answers, cuts = fit(g, m, lex)
        np.testing.assert_array_equal(n[k], count[:3])
        np.testing.assert_array_equal(yes[k], np.stack([answers[i, :, i] for i in range(3)]))
        mask = mon == m
        if g != "blind":
            for j, s in enumerate(names):
                rows = np.flatnonzero((index == j) & mask[: len(t)])
                if not len(rows):
                    continue
                raw, idx, stamps = panel.retrieve("revision-" + g, s, m)
                np.testing.assert_array_equal(stamps, t[rows])
                _, prob[rows], _ = query(*raw, idx, lex)
        np.testing.assert_array_equal(round5(prob[mask]), direct[mask])
        codes[mask] = product(prob[mask], cuts)
        records.append((count, answers, cuts))
        print(g, m, flush=True)
    count, answers, cuts = map(np.stack, zip(*records))
    return dict(periods=periods, code=codes, n=count, yes=answers, cuts=cuts)


if __name__ == "__main__":
    blocks = {}
    for g in GROUPS:
        for name, arr in collect(g).items():
            blocks[g + "_" + name] = arr
    np.savez_compressed(HERE / "mix.npz", **blocks)
