"""Optional cache rebuild for the 63-market October/November release reader."""
from __future__ import annotations

from build import HERE, DATA, encode, summarize, np
from engine.fields import series
from engine.market import SOURCE, NEW, utc
from proof.read import load


def release():
    start, end = utc("2026-10-01"), utc("2026-12-01")
    cols, packets, answers = [], [], []
    for symbol in SOURCE:
        raw = series(symbol)
        t = raw[1]
        ix = np.flatnonzero((t >= start) & (t + 3900 <= end))
        code, out, y, names = encode(raw, ix, True)
        cols.append(code)
        packets.append(out[:, :2])
        answers.append(y)
    pairs, targets = summarize(cols, packets, answers, names, "fit-december")
    meta, z = load("blind")
    assert meta["assets"] == NEW
    with np.load(DATA / "december.npz") as f:
        ids = f["codes"][:, :3]
        assert np.array_equal(f["t"], z["t"]) and np.array_equal(f["asset"], z["asset"])
    extra = np.empty((len(ids), 3), "u1")
    for j, symbol in enumerate(NEW):
        raw = series(symbol, "blind")
        mask = z["asset"] == j
        t = z["t"][mask]
        ix = np.searchsorted(raw[1], t)
        assert np.array_equal(raw[1][ix], t)
        c, out = encode(raw, ix)
        assert np.array_equal(c, ids[mask])
        extra[mask] = out
    np.savez_compressed(
        HERE / "december.npz", months=["fit-december"], pairs=pairs[None],
        targets=targets[None], C=extra[:, 0], H=extra[:, 1], active=extra[:, 2],
    )
    print("December", len(ids), int(pairs[0, :, 0].sum()))


if __name__ == "__main__":
    release()
