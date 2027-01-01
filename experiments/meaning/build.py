"""Reconstruct the 66 labels on the exact eligible hours. Stores no raw trades."""

from __future__ import annotations
from pathlib import Path
import sys
import argparse
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from engine.market import BASE, CACHE, save
from cohort import panel
from classic.experiment import year
from language.tape import labels, prepare
from context.levels import infer
from proof.read import load
from meaning.read import GROUPS, CARDS, OFFSETS, DIM


def encode(raw, ix, lex, spec):
    """All emitted features are causal. The later 13 blocks only enter labels()."""
    b, t, u = raw
    x, k, a, physical = prepare(b, t, u)
    _, _, _, w, shape = lex.encode(x[ix], k[ix])
    extra = [infer(spec[name], x[ix])[0] for name in ("ratio", "count")]
    fields = np.column_stack([physical[ix], w, shape, *extra]).astype("u1")
    answer, names, _ = labels(a, ix)
    return fields, answer.astype("u1"), names


def train(group, m, lex, spec):
    name = HERE / "data" / (m + ".npz")
    if name.exists():
        return
    begin, end = panel.date(m, -2), panel.date(m, 0)
    cols = []
    targets = []
    for symbol in BASE:
        raw = year(group, m, symbol, True)
        t = raw[1]
        ix = np.where((t >= begin) & (t + 3900 <= end))[0]
        assert t[ix[-1] + 13] <= end and t[ix[0]] == begin
        c, y, names = encode(raw, ix, lex, spec)
        cols.append(c)
        targets.append(y)
    ids = np.vstack(cols).astype("i4")
    assert (ids < CARDS).all()
    ix = np.column_stack([np.zeros(len(ids), "i4"), ids + OFFSETS])
    y = np.vstack(targets)
    # Pairwise counts are sufficient for the one-hot Gram matrix. Positive
    # counts by class are sufficient for every one of the 66 right-hand sides.
    gram = np.zeros((DIM, DIM), dtype="i4")
    cross = np.zeros((DIM, 66), dtype="i4")
    for j, u in enumerate(ix.T):
        for v in ix.T[j:]:
            M = np.bincount(DIM * u + v, minlength=DIM * DIM).reshape(DIM, DIM)
            gram += M.astype("i4")
            if u[0] != v[0]:
                gram += M.T.astype("i4")
        for k, v in enumerate(y.T):
            cross[:, k] += np.bincount(u, v, minlength=DIM).astype("i4")
    assert np.array_equal(gram[0], np.diag(gram))
    save(
        name,
        gram=gram,
        cross=cross,
        center=lex.d["profile"],
        labels=np.array(names),
        start=begin,
        end=end,
    )
    print("learned", m, gram[0, 0], flush=True)


def build(group):
    meta, z = load(group)
    test = HERE / "data" / (group + ".npz")
    ticks = z["t"].astype("datetime64[s]").astype("datetime64[M]")
    if group == "prior":
        original = panel.home
        panel.home = lambda k: CACHE / "experiments/prior/run/field" if k == "prior" else original(k)
    labels_out = np.zeros((len(ticks), 9), dtype="u1")
    codes = np.zeros((len(ticks), len(CARDS)), dtype="u1")
    for month in meta["months"]:
        start = time.perf_counter()
        mask = ticks == np.datetime64(month)
        out = CACHE / "meaning" / (group + "-" + month + ".npz")
        if not out.is_file():
            lex = panel.lexicon(group, month)
            spec = panel.specs(group, month)
            train(group, month, lex, spec)
            rows = np.nonzero(mask)[0]
            seen = 0
            with np.load(panel.store(group) / month / "context.npz") as f:
                original_ids = np.stack([f["id__" + k] for k in ("word", "shape", "ratio", "count")], -1)
                index = np.searchsorted(f["t"], z["t"][mask])
            for j, symbol in enumerate(meta["assets"]):
                local = np.flatnonzero(z["asset"][mask] == j)
                if not len(local):
                    continue
                sel = rows[local]
                raw, ix, t = panel.retrieve(group, symbol, month)
                assert np.array_equal(z["t"][sel], t)
                c, y, _ = encode(raw, ix, lex, spec)
                if not np.array_equal(c[:, 3:], original_ids[index[local], j, :]):
                    raise ValueError(f"{group} {symbol} {month} historical codes differ")
                labels_out[sel] = np.packbits(y, axis=1)
                codes[sel] = c
                seen += len(t)
            assert seen == len(rows)
            out.parent.mkdir(exist_ok=True, parents=True)
            save(out, labels=labels_out[mask], codes=codes[mask])
            print("scored", group, month, seen, round(time.perf_counter() - start, 1), flush=True)
        else:
            with np.load(out) as f:
                labels_out[mask] = f["labels"]
                codes[mask] = f["codes"]
    save(test, labels=labels_out, codes=codes, t=z["t"], asset=z["asset"])
    print(group, test.stat().st_size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="*")
    args = p.parse_args()
    for g in args.groups or GROUPS:
        build(g)
