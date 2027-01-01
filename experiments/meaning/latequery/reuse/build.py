"""Add only the missing historical training counts. Never change archived readers."""

from __future__ import annotations

import os
import resource
import sys
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
LQ = HERE.parent
sys.path.insert(0, str(HERE.parents[3]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[3]) / _sub)) if (Path(HERE.parents[3]) / _sub).is_dir() else None
import numpy as np
from cohort import panel
from engine.codec import assign
from engine.market import BASE, SOURCE
from language.dataset import one
from language.lexicon import Lexicon
from language.tape import labels
from meaning.latequery.build import future
from meaning.latequery.questions import REVISIONS, events
from meaning.latequery.reuse.score import FIELDS, GROUPS
from meaning.revision.learn import (
    FACTOR,
    ORIGIN,
    PATH,
    design,
    new_prob,
    old_prob,
    source,
    targets,
)


def serve(g, m):
    """Each direct code is given the same old labels as W for its two calibration months."""
    release = g == "blind"
    lex = Lexicon() if release else panel.lexicon(ORIGIN[g], m)
    assert lex.d["fields"][FIELDS].tolist() == ["amplitude12>1.3", "count12>1.75"]
    if not release:
        with np.load(PATH / m / "V.npz") as z:
            v_model = dict(z)
    lo, hi = panel.date(m, -2), panel.date(m)
    n = np.zeros((2, 32), "i4")
    cal = np.zeros((2, 32), "i4")
    count = np.zeros(32, "i4")
    added = np.zeros((32, 6), "i4")
    for symbol in SOURCE if release else BASE:
        if release:
            # Match the September release's original single-precision training tape.
            z = one("dev", symbol)
            t = z["t"]
            j = np.flatnonzero((t >= lo) & (t + 3900 <= hi))
            x = z["x"][j]
            old = labels(z["a"], j)[0][:, FIELDS]
        else:
            b, t, u = source(g, m, symbol)
            j = np.flatnonzero((t >= lo) & (t + 3900 <= hi))
            x, _ = design(b, t, u, j)
            old = targets(b, u, j)[:, FIELDS]
            v = assign(new_prob(x, v_model) * FACTOR, v_model["book"])
            ans = events(future(b, t, u, j))
            count += np.bincount(v, minlength=32).astype("i4")
            for k, col in enumerate(ans.T):
                added[:, k] += np.bincount(v, col, minlength=32).astype("i4")
        _, p = old_prob(x, lex)
        hi_res = np.rint(p[:, FIELDS] * 10000).astype("d")
        ids = np.rint(hi_res * 31 / 10000).astype("u1")
        for k, q in enumerate(ids.T):
            n[k] += np.bincount(q, minlength=32).astype("i4")
            cal[k] += np.bincount(q, old[:, k], minlength=32).astype("i4")
    if release:
        with np.load(LQ.parent / "data/fit-december.npz") as f:
            expected = f["cross"][0, FIELDS]
    else:
        with np.load(REVISIONS / "fit" / (m + ".npz")) as f:
            expected = f["cross"][0].sum(0)[FIELDS]
            np.testing.assert_array_equal(count, f["n"][f["fields"].tolist().index("V")])
    np.testing.assert_array_equal(cal.sum(1), expected)
    return n, cal, count, added


def collect(group):
    with np.load(LQ / ("direct_" + group + ".npz")) as f:
        periods = f["periods"]
        direct = f["n"]
        yes = f["yes"]
    rows = []
    for i, m in enumerate(periods):
        result = serve(group, m)
        np.testing.assert_array_equal(result[0], direct[i])
        if group != "blind":
            np.testing.assert_array_equal(result[3].sum(0), yes[i, 0].sum(0))
        rows.append(result)
        print(
            group,
            m,
            "max MiB",
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
            flush=True,
        )
    n, cal, vn, vq = map(np.stack, zip(*rows))
    np.savez_compressed(
        HERE / (group + ".npz"), periods=periods, direct_n=n, cal=cal, v_count=vn, v_yes=vq
    )


if __name__ == "__main__":
    chosen = sys.argv[1:] or GROUPS
    if not set(chosen) <= set(GROUPS):
        raise SystemExit("Choose from late, first and blind.")
    for g in chosen:
        collect(g)
