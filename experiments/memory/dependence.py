"""Retrospective lag analysis. Diagnostics never enter the issue-time predictors."""

import numpy as np

from stage2 import extra, panel
from tape import OUT


def cross_covariance(x, lag):
    n = len(x)
    return (x[lag:] * x[: n - lag]).sum(axis=-1)


def autocovariance(x):
    n = len(x)
    size = 2 ** (2 * n - 1).bit_length()
    eq = np.fft.rfft(x.reshape(n, -1), size, axis=0)
    prod = np.einsum("ij,ij->i", eq, eq.conj())
    return np.fft.irfft(prod)[:n]


def run():
    d = panel()
    t = d["t"]
    y = d["y"]
    with np.load(OUT / "second.npz") as q:
        resid = y - q["quick"]
    ix = (t - t[0]) // 3600
    names = (
        "bias",
        "prob",
        "w",
        "w.bag",
        "shape.bag",
        "r.bag",
        "vol.bag",
        "pace.bag",
        "prior",
        "trade",
        "avgz",
        "z",
        "x",
    )
    for name in names:
        if name == "bias":
            x = np.ones(y.shape + (1,))
        else:
            x = extra(d, name)
        feat = np.zeros((ix.max() + 1, *x.shape[1:]), dtype="f")
        feat[ix] = x * resid[..., None]
        full = autocovariance(feat.sum(1))
        own = autocovariance(feat)
        total = (full - own) / 15
        bins = [2, 7, 25, 73, 169, 337, 673]
        print(name)
        for key, ac in [("same", own), ("other", total)]:
            print(
                " ",
                key,
                np.round([1000 * ac[a:b].mean() / own[0] for a, b in zip(bins, bins[1:])], 2),
            )


if __name__ == "__main__":
    run()
