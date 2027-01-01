"""Re-use monthly input IDs and fit readers for crossed lead and horizon tests."""

from __future__ import annotations
from pathlib import Path
import sys, time
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from engine.market import BASE, save
from cohort import panel
from meaning.revision.learn import ARMS, ORIGIN, OUTPUT, design, source, load_fit, encode
from meaning.revision.obtain import months, FOLDER
from meaning.timing.read import WINDOWS, CHOSEN, INHERITED


def targets(raw, j, close=None):
    # Same arithmetic, smoothers and boundary conventions as revision/learn.py.
    b, t, u = raw
    pre = j[:, None] + np.arange(-11, 1)
    v0 = np.sqrt(np.mean((b[pre, 11] / u[0]) ** 2, axis=1))
    n = b[:, 4].astype("i8")
    n0 = n[pre].sum(1)
    scale = int(u[2] * 2)
    assert scale == 2 * u[2]
    result = []
    for wait, length in WINDOWS:
        delay, width = wait // 5, length // 5
        ii = j[:, None] + delay + np.arange(1, width + 1)
        v = np.sqrt(((b[ii, 11] / u[0]) ** 2).sum(1))
        ratio = (v / np.sqrt(width) + 0.1) / (v0 + 0.1)
        labels = [ratio > x for x in (0.45, 0.65, 0.85, 1.0, 1.3, 1.6, 2.2, 3.0)]
        left = 100 * (60 * n[ii].sum(1) + 6 * width * scale)
        right = 5 * width * n0 + 6 * width * scale
        labels.extend(left > cut * right for cut in (35, 66, 100, 175, 300))
        displacement = b[ii, 0].sum(1)
        body = displacement / u[0] / (v + 0.1)
        up = displacement > 1e-8 if close is None else close[j + delay + width] > close[j + delay]
        labels.extend((body > -0.7, up, body > 0.7))
        q = b[ii, 5] / u[1]
        flow = (b[ii, 6] * q).sum(1) / (q.sum(1) + 0.1)
        labels.extend(flow > cut for cut in (-0.3, 0, 0.3))
        peak = (b[ii, 12] / u[0]).max(1) / (v + 0.1)
        labels.extend(peak > cut for cut in (0.3, 0.5, 0.75))
        result.append(np.column_stack(labels))
    return np.stack(result, axis=1).astype("u1")


def fit(g, m):
    dest = HERE / "fit" / (m + ".npz")
    if dest.is_file():
        return
    lex = panel.lexicon(ORIGIN[g], m)
    models = load_fit(m)
    n = np.zeros((len(CHOSEN), 32), dtype="i4")
    result = np.zeros((*n.shape, len(WINDOWS), 22), "i4")
    cols = [ARMS.index(k) for k in CHOSEN]
    for name in BASE:
        raw = source(g, m, name)
        t = raw[1]
        j = np.flatnonzero((t >= panel.date(m, -2)) & (t + 3900 <= panel.date(m)))
        x, hand = design(*raw, j)
        codes, _ = encode(x, hand, lex, models)
        y = targets(raw, j)
        for a, col in enumerate(cols):
            index = codes[:, col]
            n[a] += np.bincount(index, minlength=32).astype("i4")
            design32 = np.eye(32, dtype="f")[index]
            counts = design32.T @ y.reshape(len(y), -1).astype("f")
            result[a] += counts.reshape(32, len(WINDOWS), 22).astype("i4")
    with np.load(OUTPUT / "fit" / (m + ".npz")) as f:
        np.testing.assert_array_equal(n, f["n"][cols])
        np.testing.assert_array_equal(result[:, :, INHERITED, :].reshape(*n.shape, 66), f["cross"][cols])
    save(dest, n=n, cross=result)


def evaluate(g):
    with np.load(OUTPUT / (g + ".npz")) as f:
        t, assets, indices = f["t"], f["assets"], f["asset"]
        y0 = np.unpackbits(f["labels"], axis=1, count=66)
    month = t.astype("datetime64[s]").astype("datetime64[M]")
    y = np.zeros((len(t), len(WINDOWS), 22), "u1")
    for m in months(g)[4:]:
        start = time.monotonic()
        fit(g, m)
        for i, name in enumerate(assets):
            rows = np.flatnonzero((indices == i) & (month == np.datetime64(m)))
            if not len(rows):
                continue
            raw, j, tt = panel.retrieve("revision-" + g, name, m)
            assert np.array_equal(t[rows], tt)
            old = str(np.datetime64(m, "M") - 1)
            blocks = []
            for mon in (old, m):
                with np.load(FOLDER(g) / "cells" / f"{name}-{mon}.npz") as z:
                    price = z["g"][19::20, 4]
                    blocks.append(price[-372:] if mon == old else price)
            y[rows] = targets(raw, j, np.concatenate(blocks))
        print(g, m, round(time.monotonic() - start, 1), flush=True)
    assert np.array_equal(y[:, INHERITED].reshape(len(t), 66), y0)
    save(HERE / (g + ".npz"), n=np.asarray(len(t)), labels=np.packbits(y.reshape(len(t), -1), axis=1))


if __name__ == "__main__":
    with threadpool_limits(1):
        for g in ORIGIN:
            evaluate(g)
