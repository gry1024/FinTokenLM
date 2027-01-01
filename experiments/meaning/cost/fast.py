"""Last complete window for 16 markets. This module does not change the field sender."""
from __future__ import annotations

import numpy as np
from engine.codec import assign
from language.lexicon import project
from meaning.wire.send import pack, unpack

MOVES = np.array([1, 4, 12, 30, 60, 120, 180])
SPEED = np.array([.5, .9, 1.5])


def x_from_cells(g, units):
    """Compute only the last x from the 12 completed five-minute blocks.

    g has 13 blocks so that the closing price immediately before the hour is known.
    Same quantities as engine.market.blocks and language.tape.raw_features.
    """
    n_assets = len(g)
    u, amount, number = (a[:, None] for a in units.T)
    z = g[:, -240:].reshape(n_assets, 12, 20, 8)
    r = np.diff(np.log(g[:, -241:, 4]), axis=1).reshape(n_assets, 12, 20) * 1.e4
    n, quote, signed = (z[..., j] for j in (5, 6, 7))
    count = n.sum(2)
    q = quote.sum(2)
    high = np.where(n > 0, z[..., 2], 0.).max(2)
    low = np.where(n > 0, z[..., 3], np.inf).min(2)
    span = np.log(np.divide(high, low, out=np.ones_like(high), where=count>0)) * 1.e4/u
    v2 = r * r
    energy = v2.sum(2)
    rv = np.sqrt(energy)/u
    max_r = np.sqrt(v2.max(2))/u
    minute = r.reshape(n_assets, 12, 5, 4).sum(3)
    rv1 = np.sqrt((minute*minute).sum(2))/u
    path = np.abs(r).sum(2)/u
    net = r.sum(2)/u
    traded = (n>0).sum(2)/20
    moved = (v2>0).sum(2)/20
    flip = (r[..., :-1]*r[..., 1:]).sum(2) / energy.clip(1.e-8)
    flow = signed.sum(2) / q.clip(1.e-8)
    pressure = np.abs(signed).sum(2) / q.clip(1.e-8)
    count = count/number
    q = q/amount
    out = []
    for k in (1, 3, 6, 12):
        def total(a):
            return a[:, -k:].sum(1)
        def mean(a):
            return total(a)/k
        v = np.sqrt(total(rv * rv))
        power = v/np.sqrt(k)
        activity = mean(count)
        turn = total(net)/(v+.1)
        volume_log = np.log(.1 + mean(q))
        count_log = np.log(.1 + activity)
        level = np.log(.06 + power)
        out.extend([
            count_log, volume_log, volume_log-count_log, level,
            np.arcsinh(turn), np.arcsinh(abs(turn)),
            np.log((mean(span)+.1)/(power+.1)), np.log((mean(path)+.1)/(power+.1)),
            total(q*flow)/total(q).clip(1.e-5), mean(pressure),
            count[:, -k:].max(1)/(k*activity+.1), mean(traded), mean(flip), mean(moved),
            max_r[:, -k:].max(1)/(v+.1), mean(rv1)/(power+.1)
        ])
    return np.column_stack(out).astype("f")


def normalize(x, d):
    return ((x-d["xmean"])/d["xsd"]).clip(-5., 5.)


def word(x, d):
    p = project(normalize(x, d), d)
    vec = ((p-d["center"])*d["factor"]).astype("f")
    return pack(assign(vec, d["book"]).astype("u1"))


def shape(x, d):
    return pack(assign(normalize(x, d), d["shape"]).astype("u1"))


def teacher(x, d):
    # Same 66-output network used to learn W, transmit just the last 22 readings.
    p = project(normalize(x, d), d)[:, 44:]
    return np.rint(p * 10000).astype("<u2").tobytes()


def manual(moved, speed):
    c = np.searchsorted(MOVES, moved, side="right") * 4
    c += np.searchsorted(SPEED, speed, side="right")
    return pack(c.astype("u1"))


def pace(g, units):
    n = g[:, -240:, 5].reshape(len(g), 12, 20).sum(2) / units[:, 2, None]
    return (n[:, -3:].mean(1)+.2)/(n.mean(1)+.2)


def from_cells(g, units):
    price = g[:, -241:, 4]
    moved = (price[:, 1:] != price[:, :-1]).sum(1)
    return manual(moved, pace(g, units))


def from_x(x, units, g=None):
    # Activity3 and activity12 are logs of mean(normalized trades) + .1.
    den = units[:, 2, None] * np.array([3., 12.])
    trades = np.rint((np.exp(x[:, [16,48]].astype(float))-.1)*den)
    scaled = trades / den
    speed = (scaled[:, 0]+.2)/(scaled[:, 1]+.2)
    # Aggregates alone can disagree with averaging individual normalized blocks
    # exactly at a cutoff. Preserve the published convention by using the tape.
    if g is not None and np.any(np.abs(speed[:, None]-SPEED) < 1.e-6):
        speed = pace(g, units)
    return manual(np.rint(x[:, 61]*240), speed)


def decode(payload, table):
    return table[unpack(payload), 44:]


def read_probability(payload):
    return np.frombuffer(payload, "<u2").reshape(16, 22).copy()
