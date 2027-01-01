"""Absolute volumes and prices behind a relative event. For display after settlement only."""

import numpy as np


def period(g, start):
    prices = g[:, start - 1 : start + 240, 4]
    r = np.diff(np.log(prices), axis=1) * 10000
    n = g[:, start : start + 240, 5].astype("i8")
    counts = n.reshape(len(n), 12, 20).sum(2)
    squares = (r**2).reshape(len(r), 12, 20).sum(2)
    return [
        dict(
            rv=float(np.linalg.norm(x)),
            net=float(x.sum()),
            peak=float(np.max(np.abs(x))),
            trades=int(c.sum()),
            moves=int(np.count_nonzero(x)),
            counts=c.tolist(),
            cum=np.sqrt(np.cumsum(z)).round(4).tolist(),
        )
        for x, c, z in zip(r, counts, squares)
    ]


def scales(g):
    """65 minute input and 65 minute outcome. Drop warmup and preparation time."""
    return list(zip(period(g, 20), period(g, 280)))
