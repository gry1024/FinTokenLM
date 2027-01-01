"""Recover only missing comparisons and terminal-hour packets from the local archive."""

from __future__ import annotations

import os
import resource
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[3]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
# Cap BLAS threads before importing NumPy.
from meaning.attention.common import (
    FIELDS,
    GROUPS,
    HERE,
    KEYS,
    REVISIONS,
    ROOT,
    base,
    months,
)

import numpy as np
from cohort import panel
from engine.codec import assign
from engine.fields import series
from engine.market import BASE, SOURCE
from language.dataset import one
from language.lexicon import Lexicon
from language.tape import labels
from meaning.revision.learn import ORIGIN, design, old_prob, source, targets


def round5(v):
    return np.rint(v.astype("d") * 31 / 10000).astype("u1")


def jump_training(g, m, lex):
    """Same source dates and regularization as the RV and N calibration tables."""
    lo, hi = panel.date(m, -2), panel.date(m)
    n = np.zeros(32, "i4")
    yes = np.zeros(32, "i4")
    for symbol in SOURCE if g == "blind" else BASE:
        if g == "blind":
            z = one("dev", symbol)
            t = z["t"]
            j = np.flatnonzero((t >= lo) & (t + 3900 <= hi))
            x = z["x"][j]
            y = labels(z["a"], j)[0][:, FIELDS[2]]
        else:
            b, t, u = source(g, m, symbol)
            j = np.flatnonzero((t >= lo) & (t + 3900 <= hi))
            x, _ = design(b, t, u, j)
            y = targets(b, u, j)[:, FIELDS[2]]
        _, p = old_prob(x, lex)
        k = round5(np.rint(p[:, FIELDS[2]] * 10000))
        n += np.bincount(k, minlength=32).astype("i4")
        yes += np.bincount(k, weights=y, minlength=32).astype("i4")
    if g == "blind":
        with np.load(ROOT / "data/fit-december.npz") as f:
            assert yes.sum() == f["cross"][0, FIELDS[2]]
    else:
        with np.load(REVISIONS / "fit" / (m + ".npz")) as f:
            assert yes.sum() == f["cross"][0, :, FIELDS[2]].sum()
    return n, yes


def query(b, t, u, j, lex):
    """Represent the observed 60 minutes, including rows with no known answer."""
    x, h = design(b, t, u, j)
    z, p = old_prob(x, lex)
    w = assign((p - lex.d["center"]) * lex.d["factor"], lex.d["book"])
    s = assign(z, lex.d["shape"])
    past = j[:, None] + np.arange(-11, 1)
    before = b[past, 4].sum(1).astype("i8")
    return (
        np.column_stack([w, s, h]).astype("u1"),
        np.rint(p[:, FIELDS] * 10000).astype("u2"),
        before,
    )


def observed(b, t, u, j):
    """Absolute units for a separate, ex-post reading of exactly the same two seats."""
    future = j[:, None] + np.arange(2, 14)
    past = j[:, None] + np.arange(-11, 1)
    rv = np.sqrt((b[future, 11] ** 2).sum(1))
    n = b[future, 4].sum(1)
    jump = b[future, 12].max(1)
    old_rv = np.sqrt((b[past, 11] ** 2).sum(1))
    old_n = b[past, 4].sum(1)
    quantity = np.column_stack((rv, n, jump))
    ratios = np.column_stack(
        (
            (rv + 0.1 * u[0] * np.sqrt(12)) / (old_rv + 0.1 * u[0] * np.sqrt(12)),
            (n + 2.4 * u[2]) / (old_n + 2.4 * u[2]),
            jump / (rv + 0.1 * u[0]),
        )
    )
    return quantity, ratios


def ranks(t, asset, values):
    """Four 4-bit ranks per row preserve all comparisons, including exact ties."""
    stamps, h = np.unique(t, return_inverse=True)
    grid = np.full((len(stamps), 16), -1, dtype="i8")
    grid[h, asset] = values
    # Absent candidates occupy the unused bottom ranks. No sender receives a rank.
    return (grid[h] < values[:, None]).sum(1).astype("u2")


def build(g):
    names, t, asset, words, direct, _ = base(g)
    periods = months(t)
    mm = np.unique(periods)
    teacher = np.empty((len(t), 3), "u2")
    prev = np.empty(len(t), "i8")
    magnitude = np.empty((len(t), 3))
    ratio = np.empty_like(magnitude)
    add = []
    cal = []
    for m in mm:
        lex = Lexicon() if g == "blind" else panel.lexicon(ORIGIN[g], m)
        assert lex.d["fields"][FIELDS].tolist() == KEYS
        for i, sym in enumerate(names):
            rows = np.flatnonzero((periods == m) & (asset == i))
            if not len(rows):
                # No observed prefixes were silently hidden by a future cutoff
                # in these panels. Empty months must have no retained raw feed.
                if g != "blind":
                    assert not panel.loc("revision-" + g, sym, m).exists()
                continue
            if g == "blind":
                data = series(sym, "blind")
                j = np.searchsorted(data[1], t[rows])
            else:
                data, j, _ = panel.retrieve("revision-" + g, sym, m)
            b, stamp, u = data
            np.testing.assert_array_equal(stamp[j], t[rows])
            a, p, n = query(*data, j, lex)
            np.testing.assert_array_equal(a, words[rows])
            np.testing.assert_array_equal(round5(p[:, :2]), direct[rows])
            teacher[rows], prev[rows] = p, n
            magnitude[rows], ratio[rows] = observed(*data, j)
            if g == "blind":
                continue
            # restore candidates whose past is complete at issue time even
            # though the archive cannot certify all of their next 65 minutes.
            missing = np.arange(
                t[rows[-1]] + 3600, min(stamp[-1] + 1, panel.date(m, 1) - 3899), 3600
            )
            if len(missing):
                index = np.searchsorted(stamp, missing)
                np.testing.assert_array_equal(stamp[index], missing)
                for q, ts in zip(index, missing):
                    # Strictly truncate at release time for restored, unlabeled rows.
                    w, p, n = query(b[: q + 1], stamp[: q + 1], u, np.array([q]), lex)
                    add.append([int(ts), i, *w[0], *p[0], int(n[0])])
        cal.append(jump_training(g, m, lex))
        print(
            g,
            m,
            "unresolved",
            len(add),
            "peak MiB",
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
            flush=True,
        )
    if g == "blind":
        with np.load(ROOT / "cost/teacher.npz") as f:
            # The cost experiment broadcast cross-sectional batches of 16.
            # Use exactly those issued decimal values instead of recomputing
            # asset by asset (three last-place decimal differences).
            archived = f["probabilities"].reshape(-1, 22)[:, np.array(FIELDS) - 44]
            assert np.abs(teacher.astype(int) - archived).max() <= 1
            np.testing.assert_array_equal(round5(teacher), round5(archived))
            teacher = archived
        # Keep the predetermined, entire first replay in physical units.
        first = t == t[0]
        sample = np.column_stack((prev[first], magnitude[first], ratio[first], teacher[first]))
    else:
        sample = np.empty((0, 10))
    extra = np.array(add, dtype="i8").reshape(-1, 10)
    full_t = np.r_[t, extra[:, 0]]
    full_a = np.r_[asset, extra[:, 1]]
    full_p = np.vstack((teacher, extra[:, 6:9]))
    full_n = np.r_[prev, extra[:, 9]]
    packed = ranks(full_t, full_a, full_n)
    for k in range(3):
        packed |= ranks(full_t, full_a, full_p[:, k]) << (4 * k + 4)
    flags = round5(full_p[:, 2])
    for k, threshold in enumerate((100, 600, 50)):
        flags[: len(t)] |= (magnitude[:, k] >= threshold).astype("u1") << (k + 5)
    # Save small sufficient inputs only. t and asset ordering for known rows
    # comes from the unchanged parent archive. Append unresolved rows last.
    np.savez_compressed(
        HERE / (g + ".npz"),
        extra=extra,
        rank=packed,
        flags=flags,
        thin=np.packbits(full_n < 60),
        jump=np.stack(cal),
        periods=mm,
        sample=sample,
    )


if __name__ == "__main__":
    groups = sys.argv[1:] or GROUPS
    if not set(groups) <= set(GROUPS):
        raise SystemExit("choose from late, first and blind")
    for g in groups:
        build(g)
