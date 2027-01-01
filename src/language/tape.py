"""From a complete five-minute observation to factorized, decodable market behavior.

No timestamp, symbol or information after the block is passed to the learned
word encoder. Time of day, shared by all ablations, enters the sequence model.
"""

from __future__ import annotations
import numpy as np
from engine.market import GATE as GATE, CACHE
from scipy.ndimage import maximum_filter1d

# 48 bins, zero, 46 log bins, and an open-ended right bin. One octave per positive count bin.
MAG = np.power(2.0, (np.arange(1, 47) - 19.0) / 4)
PACE = np.power(2.0, np.arange(-6.5, 7.0, 1.0))
DIR = np.array([-1.2, -0.55, -0.06, 0.06, 0.55, 1.2])
NS = (48, 16, 14, 32)
STEPS = (1, 3, 6, 12)
PATH = CACHE / "language"
PATH.mkdir(exist_ok=True, parents=True)


def rolling(x, k):
    z = np.r_[0.0, np.cumsum(x, dtype=float)]
    out = z[1:].copy()
    out[k:] -= z[1:-k]
    return out


def maximum(x, k):
    return maximum_filter1d(x, k, origin=(k - 1) // 2, mode="nearest")


def clock(t):
    h = (t % 86400) * 2 * np.pi / 86400
    dow = (t // 86400 + 3) % 7
    return np.stack(
        [
            np.sin(h),
            np.cos(h),
            np.sin(2 * h),
            np.cos(2 * h),
            np.sin(3 * h),
            np.cos(3 * h),
            dow >= 5,
            dow == 0,
        ],
        axis=-1,
    ).astype("f")


def elementary(v, b, n, peak):
    # b is the net log return, not the absolute candle body.
    i = np.where(v <= 1.0e-7, 0, 1 + np.searchsorted(MAG, v))
    k = np.where(n <= 0.0, 0, 1 + np.searchsorted(PACE, n))
    direction = np.searchsorted(DIR, b / np.maximum(v, 1e-5)) + 7 * (peak > v * 0.65)
    return np.column_stack([i, k, direction]).astype("u1")


def raw_features(m, unit, candle=False):
    """64 numbers from the last hour. Candle mode sees only closed 1m data."""
    r = m[:, 0] / unit[0]
    span = m[:, 1] / unit[0]
    q = m[:, 5] / unit[1]
    count = m[:, 4] / unit[2]
    rv = m[:, 3 if candle else 11] / unit[0]
    line = m[:, 2 if candle else 13] / unit[0]
    flow = m[:, 6]
    flow_strength = m[:, 8 if candle else 22]
    data = []
    names = []
    for k in STEPS:
        val = lambda a: rolling(a, k)
        avg = lambda a: val(a) / k
        v = np.sqrt(np.maximum(0.0, val(rv**2)))
        a = v / np.sqrt(k)
        n = avg(count)
        f = val(q * flow) / val(q).clip(1e-5)
        turn = val(r) / (v + 0.1)

        def add(name, x):
            names.append(name + str(k))
            data.append(x)

        add("activity", np.log(0.1 + n))
        add("notional", np.log(0.1 + avg(q)))
        add("rate", np.log(0.1 + avg(q)) - np.log(0.1 + n))
        add("level", np.log(0.06 + a))
        add("body", np.arcsinh(turn))
        add("trend", np.arcsinh(np.abs(turn)))
        add("span", np.log((avg(span) + 0.1) / (a + 0.1)))
        add("length", np.log((avg(line) + 0.1) / (a + 0.1)))
        add("flow", f)
        add("pressure", avg(flow_strength))
        add("burst", maximum(count, k) / (k * n + 0.1))
        if candle:
            add("close", avg(m[:, 10]))
            add("retrace", avg(m[:, 9] / unit[0]) / (a + 0.2))
            add("active", avg(m[:, 7]) / 5)
            add("committed", avg(np.abs(flow)))
            add("stable", avg(rv) / (a + 0.1))
        else:
            add("close", avg(m[:, 14]) / 20)
            add("retrace", avg(m[:, 21]))
            add("active", avg(m[:, 15]) / 20)
            add("committed", maximum(m[:, 12] / unit[0], k) / (v + 0.1))
            add("stable", avg(m[:, 3] / unit[0]) / (a + 0.1))
    return np.column_stack(data).astype("f"), names


def prepare(b, t, u):
    v = b[:, 11] / u[0]
    m = b[:, 3] / u[0]
    r = b[:, 0] / u[0]
    n = b[:, 4] / u[2]
    codes = elementary(v, r, n, b[:, 12] / u[0])
    x, _ = raw_features(b, u)
    k, _ = raw_features(b, u, True)
    state = np.column_stack([v, m, r, n, b[:, 6], b[:, 12] / u[0], b[:, 5] / u[1]]).astype("f")
    return x, k, state, codes


def labels(a, ix):
    v, m, r, n, f, j, q = a.astype("d").T
    v0 = np.sqrt(rolling(v * v, 12)[ix].clip(0) / 12)
    n0 = rolling(n, 12)[ix].clip(0) / 12
    keep = []
    names = []
    weights = []

    def band(key, x, nodes, w):
        for val in nodes:
            names.append(key + ">" + str(val))
            keep.append(x > val)
            weights.append(w / len(nodes))

    for lead, gap in ((1, 0), (3, 0), (12, 1)):
        ids = ix[:, None] + np.arange(1 + gap, lead + 1 + gap)
        vol = np.linalg.norm(v[ids], axis=1)
        power = vol / np.sqrt(lead)
        flow = (f[ids] * q[ids]).sum(1) / (q[ids].sum(1) + 0.1)
        direction = r[ids].sum(1) / (vol + 0.1)
        fast = n[ids].mean(1)
        band(
            f"amplitude{lead}",
            (power + 0.1) / (v0 + 0.1),
            [0.45, 0.65, 0.85, 1.0, 1.3, 1.6, 2.2, 3.0],
            0.6 if lead != 12 else 1.25,
        )
        band(f"count{lead}", (fast + 0.2) / (n0 + 0.2), [0.35, 0.66, 1.0, 1.75, 3.0], 0.3)
        band(f"body{lead}", direction, [-0.7, 0, 0.7], 0.16)
        band(f"flow{lead}", flow, [-0.3, 0, 0.3], 0.16)
        band(f"jump{lead}", np.max(j[ids], axis=1) / (vol + 0.1), [0.3, 0.5, 0.75], 0.20)
    return np.column_stack(keep).astype("f"), names, np.asarray(weights, "f")


def anchor(v):
    """Rolling 1h/6h scale of a five-minute observation. Only used at readout."""

    def scale(k):
        return np.sqrt((rolling(v * v, k) / k).clip(0)).clip(0.03)

    return (scale(12) ** 0.7 * scale(72) ** 0.3).astype("f")
