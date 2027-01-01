"""Repackage the development-only July version, fit variants on Apr-Jun.
This module neither imports receiver selection nor opens any test observations.
"""

from __future__ import annotations
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from engine.market import save
from engine.codec import assign
from meaning.revision import learn
from meaning.revision.read import solve, tables

ORIGIN = "2026-07"
BITS = tuple(range(1, 9))
RECODE = ["P", "Q", *["U" if k == 5 else "U" + str(k) for k in BITS]]
SIZE = dict(zip(RECODE, [32, 32, *[1 << k for k in BITS]]))
ALL = [*learn.ARMS, *RECODE]
OUTPUT = HERE / "encoder.npz"
COUNTS = HERE / "counts.npz"


def means(f, m, seed=802):
    # Same minibatch and final Lloyd passes as the existing 32-word dictionary.
    from sklearn.cluster import MiniBatchKMeans

    k = MiniBatchKMeans(
        n_clusters=m,
        n_init=4,
        max_iter=150,
        batch_size=4096,
        random_state=seed,
        reassignment_ratio=0.001,
    ).fit(f)
    c = k.cluster_centers_.astype("d")
    for _ in range(5):
        a = assign(f, c)
        num = np.zeros_like(c)
        np.add.at(num, a, f)
        den = np.bincount(a, minlength=m)[:, None]
        c = np.where(den > 0, num / den.clip(1), c)
    return c[np.argsort(c[:, 4])]


def variants(x, models):
    p = learn.new_prob(x, models["V"])[:, 44:] * learn.FACTOR[44:]
    eig, q = np.linalg.eigh(np.cov(p.T))
    basis = q[:, -5:][:, ::-1]
    # Eigenvector orientation is arbitrary, so select positive largest coordinate.
    basis *= np.sign(basis[np.argmax(abs(basis), axis=0), np.arange(5)])
    result = {"PC": basis, "cut": np.median(p @ basis, axis=0)}
    for key in RECODE[2:]:
        result[key] = means(p, SIZE[key])
        print(key, "states", len(result[key]), flush=True)
    return result


def encode(x, c, lex, models, book):
    a, raw = learn.encode(x, c, lex, models)
    data = dict(zip(learn.ARMS, a.T))
    p = raw[1][:, 44:]
    r = p * learn.FACTOR[44:]
    data["P"] = np.sum((r @ book["PC"] > book["cut"]) * (1 << np.arange(5)), axis=1)
    data["Q"] = np.rint(31 * p[:, 4].astype("d"))
    for key in RECODE[2:]:
        data[key] = assign(r, book[key])
    return np.column_stack([data[k] for k in ALL]).astype("u1"), p


def distribution(codes, n, y):
    a = np.bincount(codes, minlength=n)
    b = np.zeros((n, 66), dtype="i4")
    np.add.at(b, codes, y)
    return a.astype("i4"), b


def deploy():
    lex = learn.panel.lexicon("cohort", ORIGIN)
    models = learn.load_fit(ORIGIN)
    x, _, _ = learn.samples("late", ORIGIN, True)
    book = variants(x, models)
    del x
    x, c, y = learn.samples("late", ORIGIN, False)
    code, _ = encode(x, c, lex, models, book)
    d = {}
    original = tables(ORIGIN)
    for key, v in zip(ALL, code.T):
        n, b = distribution(v, SIZE.get(key, 32), y)
        if key in original:
            if not np.array_equal(solve(n, b), original[key]):
                raise ValueError("July table mismatch for " + key)
        else:
            d[key + "_n"] = n
            d[key + "_cross"] = b
    save(COUNTS, **d)
    archive = {}
    for k, g in {**models, "lex": lex.d, "code": book}.items():
        archive.update({k + "__" + s: f for s, f in g.items()})
    save(OUTPUT, **archive)
    print("receiver counts", len(y), "saved", OUTPUT.stat().st_size, flush=True)


def load():
    with np.load(OUTPUT) as src:
        d = {}
        for key, val in src.items():
            group, name = key.split("__")
            d.setdefault(group, {})[name] = val
    return SimpleNamespace(d=d.pop("lex")), d, d.pop("code")


if __name__ == "__main__":
    with threadpool_limits(1):
        deploy()
