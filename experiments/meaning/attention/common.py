"""Original forecasts and binary outcomes, plus shared ordinal conventions."""

from __future__ import annotations

import os
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT.parent) / _sub)) if (Path(ROOT.parent) / _sub).is_dir() else None
import numpy as np
from meaning.latequery.questions import REVISIONS, original
from meaning.ties.score import apply

GROUPS = ("late", "first", "blind")
FIELDS = [48, 55, 64]
TESTS = ("RV", "N", "J")
KEYS = ["amplitude12>1.3", "count12>1.75", "jump12>0.5"]
LQ = ROOT / "latequery"


def base(g):
    names, t, asset, word = original(g)
    if g == "blind":
        with np.load(ROOT / "data/december.npz") as f:
            y = apply(g, t, asset, np.unpackbits(f["labels"], axis=1, count=66), "also_double")[
                :, FIELDS
            ]
    else:
        with np.load(REVISIONS / (g + ".npz")) as f:
            y = np.unpackbits(f["labels"], axis=1, count=66)[:, FIELDS]
    with np.load(LQ / ("direct_" + g + ".npz")) as f:
        direct = f["codes"]
    return names, t, asset, word, direct, y


def slots(score, present):
    """Uniform sampling without replacement at the cutoff. No label is used."""
    masked = np.where(present, score, -np.inf)
    cut = np.partition(masked, -2, axis=1)[:, [-2]]
    assert np.isfinite(cut).all()
    sure = masked > cut
    tie = masked == cut
    return sure + tie * ((2 - sure.sum(1)) / tie.sum(1))[:, None]


def months(t):
    return t.astype("datetime64[s]").astype("datetime64[M]").astype("U")
