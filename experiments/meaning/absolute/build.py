"""Read the original local archive and emit only this subdirectory's audit files."""
from pathlib import Path
import sys
import os
import time

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[3]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from scipy.sparse import csr_matrix
from cohort import panel
from engine.market import BASE, save
from engine.codec import assign
from meaning.revision import learn
from meaning.absolute.model import HERE, SOURCE, ONE, GROUPS, DIM, START, packet, design, indices


def window(b, j, offset):
    # j denotes the last closed block. The first forecast block starts at t+5.
    ix = j[:, None] + offset + np.arange(12)
    rv = np.sqrt(np.sum(b[ix, 11] ** 2, axis=1))
    n = b[ix, 4].sum(1)
    return np.column_stack([rv, n])


def month_gate(initial):
    """Empirical upper quintile of the same buffered, non-overlapping hours."""
    # First origin at month start precedes the first record (index -1).
    j = np.arange(-1, len(initial) - 13, 12)
    outcome = window(initial, j, 2)
    k = (4 * len(j) + 4) // 5 - 1
    return np.partition(outcome, k, axis=0)[k]


def scale(u):
    return np.array([u[0] * np.sqrt(12), 12 * u[2]])


def training(group, m, full_matrix=False):
    book = panel.lexicon(learn.ORIGIN[group], m)
    start, stop = panel.date(m, -2), panel.date(m)
    gram = np.zeros((DIM + 2, DIM + 2))
    for asset in BASE:
        b, t, unit = learn.source(group, m, asset)
        line = month_gate(b[t <= panel.date(m, -3)])
        j = np.flatnonzero((t >= start) & (t + 3900 <= stop))
        history, hand = learn.design(b, t, unit, j)
        x, p = learn.old_prob(history, book)
        w = assign((p - book.d["center"]) * book.d["factor"], book.d["book"])
        s = assign(x, book.d["shape"])
        ids = np.column_stack([w, s, hand]).astype("u1")
        features = design(window(b, j, -11), scale(unit), line, ids)
        target = window(b, j, 2) > line
        full = csr_matrix(np.column_stack([features, target]))
        gram += (full.T @ full).toarray()
        del full, features, x, p, history
    # All four older encoders and their counts must agree with the original revision.
    with np.load(SOURCE / "fit" / (m + ".npz")) as f:
        for name in ONE[:4]:
            k = START[name]
            np.testing.assert_array_equal(gram[0, k:k + 32], f["n"][list(f["fields"]).index(name)])
    return gram if full_matrix else gram[indices()]


def observed(group, z, m, idx):
    past, actual = (np.zeros((idx.size, 2)) for _ in range(2))
    gates, units = (np.full((len(z["assets"]), 2), np.nan) for _ in range(2))
    folder = "revision-" + group
    for i, asset in enumerate(z["assets"]):
        pick = np.flatnonzero(z["asset"][idx] == i)
        if not len(pick):
            continue
        initial, _ = panel.monthfile(folder, asset, str(np.datetime64(m, "M") - 4))
        (b, t, unit), j, h = panel.retrieve(folder, asset, m)
        np.testing.assert_array_equal(z["t"][idx[pick]], h)
        np.testing.assert_array_equal(t[j + 13], h + 3900)
        gates[i], units[i] = month_gate(initial), scale(unit)
        past[pick], actual[pick] = window(b, j, -11), window(b, j, 2)
    return past, actual, gates, units


def build(group):
    z = packet(group)
    periods, ix = np.unique(z["t"].astype("datetime64[s]").astype("datetime64[M]"), return_inverse=True)
    stats, gates, units = [], [], []
    n = len(z["t"])
    values = np.empty((n, 2, 2))
    for i, m in enumerate(periods.astype(str)):
        start = time.monotonic()
        rows = np.flatnonzero(ix == i)
        stats.append(training(group, m))
        past, outcome, line, unit = observed(group, z, m, rows)
        values[rows, 0], values[rows, 1] = past, outcome
        gates.append(line)
        units.append(unit)
        print(m, len(rows), "rows", int(stats[-1][0]), "fit", round(time.monotonic()-start, 2), "s", flush=True)
    count = values[:, :, 1]
    np.testing.assert_array_equal(count, count.astype("u4"))
    save(HERE / (group + ".npz"), t=z["t"], asset=z["asset"], assets=z["assets"],
         months=periods.astype(str), stats=np.stack(stats), gates=np.stack(gates), units=np.stack(units),
         volatility=values[:, :, 0].T, trades=count.T.astype("<u4"))


if __name__ == "__main__":
    for g in GROUPS:
        build(g)
