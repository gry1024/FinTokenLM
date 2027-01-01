"""Predictive rate experiment. The only inputs to fitting are the three-month source archive."""

from __future__ import annotations

from time import process_time

import numpy as np
from dispatch import coding
from scipy.special import expit, logit

FAMILIES = ("S", "D", "A", "F")
EXTRA = ("S55", "D55", "A55", "F55", "F88")
FLOATS = {"C": 32, "T": 32, "H": 16}
SHARED = {"P" + str(b): ((b + 2) // 2, (b + 1) // 2) for b in range(1, 9)}
SHARED.update({"P" + str(b) + "N": (b // 2, b // 2 + 1) for b in range(2, 9, 2)})


def candidates():
    """name, risk width, acceleration width, actual joint width."""
    for name, (r, c) in SHARED.items():
        yield name, r, c, r + c - 1
    for b in range(1, 9):
        for k in FAMILIES:
            for r in range(b + 1):
                yield k + str(r) + str(b - r), r, b - r, b
    for key in EXTRA:
        r, c = map(int, key[1:])
        yield key, r, c, r + c
    for name, width in FLOATS.items():
        yield name, width, width, 2 * width


def odds(p):
    return logit(np.asarray(p, float).clip(1e-6, 1.0 - 1e-6))


def compact_coordinate(bits):
    return np.sin((np.arange(1 << bits) + 0.5) * (0.5 * np.pi / (1 << bits))) ** 2


def center(x, s):
    n = np.bincount(s, minlength=32)
    return np.divide(np.bincount(s, x, minlength=32), n, out=np.full(32, x.mean()), where=n > 0)


def conditional_centers(x, s, b):
    k = 1 << b
    c = np.tile(coding.lloyd(x, k), (32, 1))
    for level in range(32):
        v = x[s == level]
        if len(v) >= 4 * k:
            c[level] = coding.lloyd(v, k)
    return c


def ordinal(x, s, cuts):
    q = np.empty(len(x), dtype=np.uint8)
    for level in range(32):
        i = s == level
        q[i] = np.searchsorted(cuts[level], x[i])
    return q


def observations(v, kind, j):
    return v["specialists" if kind in ("D", "T") else "p"][:, j]


def encode_axis(v, k, j, b, spec):
    """Output a single integer per row. The receiver has only one local level."""
    s = v["side"][:, j]
    x = observations(v, k, j)
    if not b:
        return np.zeros(len(x), dtype="u1")
    if k in ("S", "D"):
        return ordinal(x, s, spec["cut"])
    if k == "F":
        a = (2 / np.pi) * np.arcsin(np.sqrt(x.clip(0.0, 1.0)))
        return np.minimum(a * (1 << b), (1 << b) - 1).astype("u1")
    if k == "A":
        return np.searchsorted(spec["cut"], odds(x) - spec["mean"][s]).astype("u1")
    raise KeyError(k)


def sufficient(s, cell, y, k):
    """Pad the small alphabets to 32 columns to match dispatch exactly."""
    s = np.asarray(s, int)
    addr = s * k + cell
    n = np.bincount(addr, minlength=k * 32).reshape(32, k)
    event = np.bincount(addr, weights=y, minlength=k * 32).reshape(32, k)
    reference = np.broadcast_to(center(y, s)[:, None], n.shape)
    return np.divide(event, n, out=reference.copy(), where=n > 0), n


def fit_reader(v, d, q0, q1, j, b, k, knots=None):
    if b == 0:
        # The same local-only probability as the official no-message control.
        level = d["side"][:, j]
        prob = coding.lookup(level, q1, d["y"][:, j])[0][:, 0]
        return {"level": prob}
    width = max(32, 1 << b)
    freq, n = sufficient(d["side"][:, j], q1, d["y"][:, j], width)
    if k in ("A", "F"):
        # A's local intercept absorbs the sender's state offset.
        line = compact_coordinate(b) if k == "F" else expit(knots)
        proto = np.full(freq.shape, 0.5)
        proto[:, : 1 << b] = line
    else:
        proto, _ = sufficient(v["side"][:, j], q0, observations(v, k, j), width)
    level = np.broadcast_to(np.arange(32)[:, None], freq.shape)
    coef = coding.continuous(level, proto, freq, n)
    if k == "F":
        return {"coef": coef}
    if k == "A":
        return {"coef": coef, "line": line}
    table = expit(coef[:32, None] + coef[-1] * odds(proto[:, : 1 << b]))
    return {"table": table}


def receive(reader, s, code, kind, b):
    if b == 0:
        return reader["level"][s]
    if "table" in reader:
        return reader["table"][s, code]
    coef = reader["coef"]
    if kind == "A":
        p = reader["line"][code]
    elif kind == "F":
        p = compact_coordinate(b)[code]
    else:
        p = code
    return expit(coef[s] + coef[-1] * odds(p))


def parity(v, centers, widths):
    """Generalized same-parity geometry. Packet contains all r bits and c-1 free bits."""
    _a, b = widths
    result = np.empty(len(v["p"]), dtype="u1")
    for start in range(0, len(result), 16384):
        sl = slice(start, start + 16384)
        s = v["side"][sl]
        p = v["p"][sl]
        best = []
        for par in (0, 1):
            cost = 0.0
            ix = []
            for j in (0, 1):
                dist = (centers[j][s[:, j], par::2] - p[:, j, None]) ** 2 * coding.WEIGHT[j]
                i = dist.argmin(1)
                cost = cost + dist[np.arange(len(i)), i]
                ix.append(2 * i + par)
            best.append(((ix[0] << (b - 1)) + (ix[1] >> 1), cost))
        even, x = best[0]
        odd, y = best[1]
        result[sl] = np.where((x < y) | ((x == y) & (even < odd)), even, odd)
    return result


def fields(word, b, shared=False):
    if not shared:
        return word >> b, word & ((1 << b) - 1)
    first = word >> (b - 1)
    return first, ((word & ((1 << (b - 1)) - 1)) << 1) + (first & 1)


def get_spec(meta, prefix):
    return {
        key[len(prefix) + 1 :]: value
        for key, value in meta.items()
        if key.startswith(prefix + ".")
    }


def axis_id(k, j, b):
    return f"{k}{j}_{b}"


def fit(v, d):
    """Fit once per source fold. Training times exclude the shared original network."""
    spec = {}
    clocks = {}

    def record(prefix, items):
        spec.update({prefix + "." + k: a for k, a in items.items()})

    for k in FAMILIES:
        for j in (0, 1):
            x = observations(v, k, j)
            s = v["side"][:, j]
            for b in range(9):
                name = axis_id(k, j, b)
                begin = process_time()
                cuts = {}
                knots = None
                if b and k in ("S", "D"):
                    points = conditional_centers(x, s, b)
                    cuts["cut"] = 0.5 * (points[:, 1:] + points[:, :-1])
                    if k == "S" and b <= 5:
                        spec[name + ".centers"] = points
                elif b and k == "A":
                    z = odds(x)
                    cuts["mean"] = center(z, s)
                    knots = coding.lloyd(z - cuts["mean"][s], 1 << b)
                    cuts["cut"] = 0.5 * (knots[1:] + knots[:-1])
                middle = process_time()
                q0 = encode_axis(v, k, j, b, cuts) if k in ("S", "D") else None
                q1 = encode_axis(d, k, j, b, cuts)
                read = fit_reader(v, d, q0, q1, j, b, k, knots)
                record(name + ".encoder", cuts)
                record(name + ".reader", read)
                clocks[name] = (middle - begin, process_time() - middle)
    for key, widths in SHARED.items():
        names = [axis_id("S", j, b) for j, b in enumerate(widths)]
        centers = [spec[name + ".centers"] for name in names]
        begin = process_time()
        q0 = fields(parity(v, centers, widths), widths[1], True)
        q1 = fields(parity(d, centers, widths), widths[1], True)
        for j, b in enumerate(widths):
            read = fit_reader(v, d, q0[j], q1[j], j, b, "S")
            record(key + ".reader" + str(j), read)
        clocks[key] = (sum(clocks[name][0] for name in names), process_time() - begin)
    for key, bits in FLOATS.items():
        begin = process_time()
        for j in (0, 1):
            p = observations(d, key, j).astype("f" if bits == 32 else "f2").astype(float)
            coef = coding.continuous(d["side"][:, j], p, d["y"][:, j])
            record(key + ".reader" + str(j), {"coef": coef})
        clocks[key] = (0.0, process_time() - begin)
    for name, value in clocks.items():
        spec["time." + name] = np.asarray(value)
    return spec


def protocol(spec, key):
    """Return aggregate encoder and separate receiver parameter sets."""
    if key in SHARED or key in FLOATS:
        send = {}
        if key in SHARED:
            send = (
                {
                    "centers3": np.stack(
                        [spec[axis_id("S", j, b) + ".centers"] for j, b in enumerate(SHARED[key])]
                    )
                }
                if key == "P5"
                else {
                    str(j): spec[axis_id("S", j, b) + ".centers"]
                    for j, b in enumerate(SHARED[key])
                }
            )
        read = [get_spec(spec, key + ".reader" + str(j)) for j in range(2)]
        return send, read, spec["time." + key]
    names = [axis_id(key[0], j, int(b)) for j, b in enumerate(key[1:])]
    send = {}
    for j, name in enumerate(names):
        for k, v in get_spec(spec, name + ".encoder").items():
            send[k + str(j)] = v
    read = [get_spec(spec, n + ".reader") for n in names]
    return send, read, sum(spec["time." + n] for n in names)
