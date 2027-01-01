"""As-of inference for a common signal. No recipient labels in this interface."""

from __future__ import annotations

import numpy as np

from panel import H
from bridge import Contrast, placement, shift
from impulse import source, estimate, exposure, scores, calibrate, encode_scalar

# Each key on the left maps to the input consumed by a single sender.
DISCRETE = {
    "W": "wmean",
    "W_freq": "w",
    "W_diff": "delta",
    "W_history": "sequence",
    "Shape": "shape",
    "Rand": "random",
    "R5": "past",
    "Vol5": "vol",
    "Rel5": "relative",
    "Intensity5": "intensity",
    "Dir5": "direction",
    "Sign5": "sign5",
    "D1": "fixed1",
    "D3": "fixed3",
    "D5": "fixed5",
    "DK5": "bar5",
}
# For continuous features allow a scalar per sender, then compress the same scalar.
COMPRESS = {
    "B": "body",
    "K": "minute",
    "BW": "body+wmean",
    "Xpeer": "x",
    "Z": "z",
    "Kpeer": "candle",
    "Omit": "nondirectional",
    "Long": "one_hour",
    "Mkt": "market",
    "RV": "summary",
    "All": "raw",
    "BZ": "body+z",
    "BF": "body+w",
}
PRIMARY = (("W", "X"), ("B5", "X"), ("BW5", "B5"), ("B5", "D5"), ("B5", "K5"))
PRIMARY_NAMES = tuple(dict.fromkeys(k for pair in PRIMARY for k in pair))


def pack(ids):
    """One order-fixed frame per hour, most significant bits first."""
    if ids.shape[1] != 16 or ids.max() > 31 or ids.min() < 0:
        raise ValueError("16 five-bit symbols expected")
    bits = np.unpackbits(ids.astype("u1")[..., None], axis=2)[:, :, -5:]
    return np.packbits(bits.reshape(len(ids), 80), axis=1)


def unpack(frame):
    bits = np.unpackbits(frame, axis=1).reshape(len(frame), 16, 5)
    return bits @ np.array([16, 8, 4, 2, 1], dtype="u1")


def diagnostics(hist, current, v, u, b_train, b_test):
    """Can the received ID recover net direction or the fitted signal on held-out sender hours?"""
    out = {}
    for name, yt, y in [
        ("direction", v["plain"][H:].astype(float).mean(2), u["plain"][H:].astype(float).mean(2)),
        ("signal", b_train, b_test),
    ]:
        h = hist.ravel().astype(int)
        n = np.bincount(h, minlength=32)
        z = np.bincount(h, weights=yt.ravel(), minlength=32)
        mu = yt.mean()
        lookup = np.divide(z, n, out=np.full_like(z, mu), where=n > 0)
        pred = lookup[current.astype(int)]
        for unit, observed, fitted in [("one", y, pred), ("mean", y.mean(1), pred.mean(1))]:
            out[f"{name}_{unit}_sse"] = np.square(observed - fitted).sum()
            out[f"{name}_{unit}_sst"] = np.square(observed - mu).sum()
    return out


def forecast(v, u, recipient, profile):
    """v=source training rows; u=as-of source rows; recipient=local X forecast and observed data."""
    if set(recipient) != set(("p", "x", "z", "market", "t")) or "y" in u:
        raise ValueError("future data in forecast input")
    if not np.array_equal(u["t"], recipient["t"]) or v["t"][-1] + 3900 > u["t"][0]:
        raise ValueError("unmatched clock or incomplete fit label")
    model = Contrast(v, recipient)
    rate = np.pi / (np.sqrt(3) * np.std(model.e))
    p = recipient["p"]
    q = {"X": p}
    index = np.arange(H, len(u["t"]) + H)
    old = index - placement(u["t"])
    symbols = {}
    audit = {
        "decliners": (u["plain"][H:, :, -1] < -1.0e-8).sum(1),
        "decliners_fp": (u["market"][H:, :, 12] < 0).sum(1),
        "rate": rate,
    }
    weights = {}
    for name, key in {**DISCRETE, **COMPRESS}.items():
        fit = estimate(model, v, key, profile)
        s = scores(u, key, profile, fit)
        discount = exposure(model, fit)

        def with_market(a):
            return shift(p, a.mean(1)[:, None] - discount, rate)

        if name in DISCRETE:
            news = s
            title = name
            if name in ("W", "Shape", "R5", "Vol5", "Rel5"):
                tag = "w" if name == "W" else key
                symbols[name] = (v[tag][H:], u[tag][H:])
            elif name in ("Rand", "D5"):

                def ids(pool):
                    z = source(pool, key, profile)[H:]
                    return z.argmax(2) if name == "Rand" else z[..., 0].astype("u1")

                symbols[name] = (ids(v), ids(u))
            if name == "W":
                f = pack(u["w"][H:])
                if not np.array_equal(unpack(f), u["w"][H:]):
                    raise ArithmeticError("W frame")
                audit["w_frame"] = f
                audit["w_contribution"] = s[H:].mean(1)
                audit["w_discount"] = discount
                weights["w_lookup"] = profile @ fit["beta"] - fit["level"]
        else:
            q[name] = with_market(s[H:])
            c = calibrate(fit["scores"])
            ids = encode_scalar(s, c)
            title = name + "5"
            news = c[ids]
            symbols[title] = (encode_scalar(fit["scores"], c), ids[H:])
            if name == "B":
                b_train, b_test = fit["scores"], s[H:]
                f = pack(ids[H:])
                received = unpack(f)
                if not np.array_equal(received, ids[H:]):
                    raise ArithmeticError("B frame")
                news[H:] = c[received]
                audit.update(b_frame=f, b_contribution=news[H:].mean(1), b_discount=discount)
                weights.update(b_beta=fit["beta"], b_centers=c, b_intercept=-fit["level"])
                for j in (1, 2, 3, 4):
                    centers = calibrate(fit["scores"], j)
                    q[name + str(j)] = with_market(centers[encode_scalar(b_test, centers)])
        q[title] = with_market(news[H:])
        if title in ("W", "B5"):
            q[title + "_stale"] = with_market(news[old])
            q[title + "_delay1"] = with_market(news[index - 1])
            q[title + "_silence"] = shift(p, -discount, rate)
            q[title + "_public"] = shift(p, news[H:].mean(1)[:, None], rate)
    del model
    # Secondary attribution check. Do not use a recipient's local Z in either regression.
    model = Contrast(v, recipient, kind="x")
    rate2 = np.pi / (np.sqrt(3) * np.std(model.e))
    fit = estimate(model, v, "body", profile)
    c = calibrate(fit["scores"])
    av = c[encode_scalar(scores(u, "body", profile, fit)[H:], c)].mean(1)
    q["B5_without_Z"] = shift(p, av[:, None] - exposure(model, fit), rate2)
    del model

    # Sensitivity only. Treat sub-1e-8 normalized displacements as zero before taking a sign.
    def clean(feed):
        a = feed["market"].copy()
        a[..., 2::5] = np.where(abs(a[..., 3::5]) < 1e-8, 0.0, a[..., 2::5])
        return dict(feed, market=a)

    clean_fit = clean(v)
    model = Contrast(clean_fit, clean(recipient))
    rate3 = np.pi / (np.sqrt(3) * model.e.std())
    for title, k in [
        ("B5", "body"),
        ("W", "wmean"),
        ("D5", "fixed5"),
        ("BW5", "body+wmean"),
        ("K5", "minute"),
    ]:
        fit = estimate(model, clean_fit, k, profile)
        s = scores(u, k, profile, fit)[H:]
        if title not in ("W", "D5"):
            c = calibrate(fit["scores"])
            s = c[encode_scalar(s, c)]
        q["flat_" + title] = shift(p, s.mean(1)[:, None] - exposure(model, fit), rate3)
    measurements = {k: diagnostics(*a, v, u, b_train, b_test) for k, a in symbols.items()}
    return q, audit, weights, measurements
