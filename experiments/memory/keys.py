"""Every code is determined before receiving its hour's outcome."""

from __future__ import annotations

import numpy as np
from scipy.special import logit

from feedback import logits


def normalize(x, lower=1.0):
    return x / np.sqrt((x * x).sum(-1, keepdims=True)).clip(lower)


def hard(d, label):
    if label == "i":
        return np.clip(d["i"].astype(int) - 6, 0, 31)
    if label == "pace":
        return d["intensity"]
    if label == "dir":
        return d["d"]
    if label == "time":
        return np.broadcast_to((d["t"] // 3600 % 24)[:, None, None], d["p"].shape + (1,))
    if label == "prob":
        return np.clip(np.floor((logits(d["p"]) + 8.0) * 2), 0, 31).astype("i")[:, :, None]
    if label == "older":
        return d["w"]
    return d[label + "_id"]


def compact(d):
    """Continuous multiscale physical state. All transforms are fixed."""
    h = d["history"]
    return np.stack(
        [
            h[..., 2],
            h[..., 2] - h[..., 3],
            h[..., 3] - h[..., 4],
            h[..., 0] - h[..., 2],
            h[..., 1] - h[..., 2],
            h[..., 7],
            h[..., 7] - h[..., 8],
            h[..., 8] - h[..., 9],
            h[..., 5] - h[..., 7],
            h[..., 6] - h[..., 7],
            d["short"] - 0.5,
        ],
        axis=-1,
    ).clip(-3, 3)


def continuous(d, label):
    if label in ("x", "z", "avgz"):
        z = d[label]
    elif label == "prior":
        z = compact(d)
    elif label == "scalar":
        z = np.stack(
            [
                d["pvol"] + 1,
                d["prisk"] - 0.1,
                d["history"][..., 2],
                (logits(d["prisk"]) - logit(0.2)) / 4,
            ],
            axis=-1,
        )
    else:
        raise KeyError(label)
    return normalize(z.astype("f"), lower=np.sqrt(0.25 * z.shape[-1]))


def memory(d, name):
    if name in ("prior", "scalar", "x", "z", "avgz"):
        return continuous(d, name)
    label, _, kind = name.partition(".")
    x = hard(d, label)
    n, m, h = x.shape
    if not kind or kind == "last":
        return np.eye(32, dtype="f")[x[..., -1]]
    idx = x.ravel() + 32 * np.repeat(np.arange(n * m), h)

    def bag(weights):
        w = np.broadcast_to(weights / h, x.shape)
        return np.bincount(idx, w.ravel(), minlength=32 * n * m).reshape(n, m, 32).astype("f")

    if kind == "bag":
        return normalize(bag(np.ones(h)), 0.4)
    if kind == "slope":
        return normalize(bag(np.linspace(-1.0, 1.0, h)), 0.2)
    raise ValueError(name)
