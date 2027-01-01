"""Build the one-word field reader from the release dictionary. No alignment to outcomes."""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[1]) / _sub)) if (Path(HERE.parents[1]) / _sub).is_dir() else None
from engine.market import utc, NEW, SOURCE, save
from language.dataset import one
from language.tape import labels
from language.lexicon import Lexicon
from proof.read import load
from meaning.read import DIM, OFFSETS


def message(d, j, lex):
    _, _, _, w, h = lex.encode(d["x"][j], d["k"][j])
    # The original release does not require extra one-number teachers.
    c = np.column_stack([d["c"][j], w, h])
    target, names, _ = labels(d["a"], j)
    return c, target, names


def train(lex):
    gram = np.zeros((DIM, DIM), "i4")
    cross = np.zeros((DIM, 66), "i4")
    begin, end = utc("2026-10-01"), utc("2026-12-01")
    for sym in SOURCE:
        d = one("dev", sym)
        j = np.where((d["t"] >= begin) & (d["t"] + 3900 <= end))[0]
        c, answer, fields = message(d, j, lex)
        ix = np.column_stack([np.zeros(len(j), dtype="i4"), c + OFFSETS[:5]])
        # Co-occurrence and positive-label counts, all from the earlier months.
        for u in ix.T:
            for v in ix.T:
                gram += np.bincount(DIM * u + v, minlength=DIM * DIM).reshape(DIM, DIM).astype("i4")
            for k, p in enumerate(answer.T):
                cross[:, k] += np.bincount(u, p, minlength=DIM).astype("i4")
    save(
        HERE / "data/fit-december.npz",
        gram=gram,
        cross=cross,
        labels=np.array(fields),
        center=lex.d["profile"],
        start=begin,
        end=end,
    )
    print("fit", len(SOURCE), gram[0, 0])


def test(lex):
    meta, z = load("blind")
    assert NEW == meta["assets"]
    t = z["t"].astype("i8")
    codes = np.empty((len(t), 5), "u1")
    y = np.empty((len(t), 9), "u1")
    for i, s in enumerate(meta["assets"]):
        d = one("blind", s)
        take = z["asset"] == i
        j = np.searchsorted(d["t"], t[take])
        assert np.array_equal(d["t"][j + 13], t[take] + 3900)
        info, answer, _ = message(d, j, lex)
        y[take] = np.packbits(answer.astype("u1"), axis=1)
        codes[take] = info
    save(HERE / "data/december.npz", t=z["t"], asset=z["asset"], labels=y, codes=codes)
    print("test", len(NEW), len(t))


if __name__ == "__main__":
    dic = Lexicon()
    train(dic)
    test(dic)
