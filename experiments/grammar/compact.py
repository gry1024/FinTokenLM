"""Four explicit order features conditioned on IPD summaries and the word bag.

Place next to trajectory.py. The reader sees current R and H, and the twelve
completed tuples I,P,D,label. It never sees unquantized prices or volumes.
The source triple (b, t, u) is only used to encode those observations and to
compute the buffered evaluation label. The caller supplies every data source.
"""

import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit

if __package__:
    from . import trajectory as tr
else:
    import trajectory as tr

MODES = ("ipd", "bag", "slope", "shuffle", "tuples")


def book(streams, lo, hi, lex, spec):
    """Fit the attached label meanings once on the dictionary month."""
    q = tr.book(streams, lo, hi, lex, spec)
    return dict(q, amp=lex.amp, rate=lex.rate)


def series(raw, lo, hi, step, lex, spec):
    """Encode one market at step=1200 or step=3600 using UTC seconds."""
    from grammar.conditional_table import issue
    from language.tape import elementary

    b, stamp, u = raw
    rows = issue(raw, lo - 3300, hi, 300, lex, spec)
    positions = np.flatnonzero((rows["t"] >= lo) & (rows["t"] % step == 0))
    prev = positions[:, None] + np.arange(-11, 1)
    if not positions.size or prev.min() < 0:
        raise ValueError("Missing full 12-code history")
    d = {k: rows[k][positions] for k in ("r", "speed", "short", "y", "t")}
    d.update({k: rows[k][prev] for k in tr.TAGS})
    x = b[np.searchsorted(stamp, rows["t"])]
    ipd = elementary(x[:, 11] / u[0], x[:, 0] / u[0], x[:, 4] / u[2], x[:, 12] / u[0])
    for j, key in enumerate("ipd"):
        d[key] = ipd[prev, j]
    return d


def gather(streams, lex, spec, cuts=None):
    """streams yields (asset_index, (b,t,u), lo, hi). lo/hi delimit a fold.

    Training when cuts=None. In testing pass the fitted H cut points to
    retain exactly the same 8-by-4 calibration quantiles as grammar.order.
    """
    step = 1200 if cuts is None else 3600
    rows = []
    for j, raw, lo, hi in streams:
        d = series(raw, lo, hi, step, lex, spec)
        d["j"] = np.full(len(d["t"]), j, dtype="i2")
        rows.append(d)
    data = {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}
    if cuts is None:
        cuts = {k: np.quantile(data[k], np.arange(1, n) / n) for k, n in (("speed", 8), ("short", 4))}
    data["h"] = (
        4 * np.searchsorted(cuts["speed"], data.pop("speed"))
        + np.searchsorted(cuts["short"], data.pop("short"))
    ).astype("u1")
    return data, cuts


def moments(d, book, tag, method, train):
    """Nine permutation-invariant statistics, two ages and two slopes."""
    v = book["amp"][d["i"]].astype("d")
    n = book["rate"][d["p"]].astype("d")
    direction = d["d"].astype("i4")
    jump = direction >= 7
    signed = (direction % 7 - 3) / 3.0
    power = v * v
    total = power.sum(1)
    x = np.column_stack(
        (
            np.log(0.1 + np.sqrt(total / 12)),
            np.log(0.1 + n.mean(1)),
            np.log(0.1 + v[:, -1]),
            np.log(0.1 + n[:, -1]),
            power.max(1) / (0.01 + total),
            jump.mean(1),
            jump[:, -1],
            (v * signed).sum(1) / (0.1 + np.sqrt(total)),
            signed[:, -1],
        )
    )
    if method in ("tuples", "shuffle"):
        perm = tr.shuffled(len(v), train)[:, :11]

    def age(a, floor):
        prior = a[:, :11]
        if method == "tuples":
            prior = np.take_along_axis(prior, perm, axis=1)
        return (prior @ tr.AGE) / (prior.sum(1) + floor)

    cols = [x, age(power, 0.01), age(n, 0.1)]
    if method not in ("ipd", "bag"):
        code = d[tag][:, :11]
        if method in ("tuples", "shuffle"):
            code = np.take_along_axis(code, perm, axis=1)
        cols.extend((book[tag][:, k][code] @ tr.AGE) / 11.0 for k in (0, 1))
    return np.column_stack(cols)


def design(d, book, tag, method, transform=None):
    x = tr.sparse_codes(d, None if method == "ipd" else tag)
    y = moments(d, book, tag, method, transform is None)
    if transform is None:
        transform = y.mean(0), y.std(0).clip(0.01)
    norm = ((y - transform[0]) / transform[1]).clip(-5.0, 5.0)
    return hstack((x, csr_matrix(norm)), format="csr"), transform


def estimate(train, test, book, tag="w", method="slope"):
    if tag not in tr.TAGS or method not in MODES:
        raise ValueError((tag, method))
    if int(np.max(train["t"])) + 3900 > int(np.min(test["t"])):
        raise ValueError("A calibration label has not matured before the test")
    x, transform = design(train, book, tag, method)
    weights = tr.fit(x, train["y"])
    del x
    z, _ = design(test, book, tag, method, transform)
    p = expit(z @ weights[:-1] + weights[-1])
    return p, weights, transform


def readout(train, test, book, tag="w", method="slope"):
    """Predict in input row order. No test label is consumed here."""
    return estimate(train, test, book, tag, method)[0]
