"""Temporal slope of a 12-word path, conditioned on R, H, final ID and bag.

Accepts the dictionaries returned by grammar.order.gather, with one row per
origin. No extra raw input, market labels or test-target information. Learn
a separate two-number meaning for each ID in the dictionary fit month.
The current month and the two readout months never enter that step.

    semantic = book(fit_streams, lo3, hi3, lex, spec)
    p = readout(train, test, semantic, tag="w", method="slope")
    placebo = readout(train, test, semantic, tag="w", method="shuffle")

The fit_streams generator emits (b,t,u) for each dictionary source, using
the same old unit period as that fold. lo3 and hi3 are UTC seconds delimiting
the dictionary month. Training and testing H must share calibration cuts.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.sparse import csr_matrix, hstack

REG = 8.0
AGE = np.linspace(-1.0, 1.0, 11)
TAGS = ("w", "vol", "shape")
ARMS = ("slope", "shuffle", "clock32", "shuffle32", "variation", "bag", "last")


def book(streams, lo, hi, lex, spec):
    from context.levels import infer, hourly_y
    from language.tape import prepare
    from engine.market import GATE

    n = {k: np.zeros(32, dtype="i8") for k in TAGS}
    total = {k: np.zeros((32, 2)) for k in TAGS}
    for b, t, u in streams:
        ii = np.flatnonzero((t >= lo) & (t + 3900 <= hi))
        if not len(ii) or ii[0] < 11 or ii[-1] + 13 >= len(t):
            raise ValueError("Need one hour of history and 65 minutes of labels")
        first = max(0, ii[0] - 72)
        sl = slice(first, ii[-1] + 14)
        x, z, a, _ = prepare(b[sl], t[sl], u)
        i = ii - first
        x = x[i]
        w, shape = lex.encode(x, z[i])[-2:]
        vol = infer(spec["vol"], x)[0]
        rv = hourly_y(a, i) * GATE
        now = np.linalg.norm(a[i[:, None] + np.arange(-11, 1), 0].astype("d"), axis=1)
        y = np.column_stack(
            [np.log(rv + 0.1), np.log((rv / np.sqrt(12) + 0.1) / (now / np.sqrt(12) + 0.1))]
        )
        for k, code in (("w", w), ("vol", vol), ("shape", shape)):
            n[k] += np.bincount(code, minlength=32)
            total[k] += np.stack([np.bincount(code, weights=v, minlength=32) for v in y.T], axis=1)
    global_mean = total["w"].sum(0) / n["w"].sum()
    # Very sparse cells revert to the global mean. No calibration label here.
    return {k: (total[k] + 32 * global_mean) / (n[k][:, None] + 32) for k in TAGS}


def sparse_codes(d, tag):
    """Same R, H, RxH, last and earlier count features as grammar.order."""
    r, h = d["r"].astype("i4"), d["h"].astype("i4")
    n = len(r)
    cols = [r, 32 + h, 64 + 32 * r + h]
    val = [1.0, 1.0, 0.5]
    width = 1088
    if tag is not None:
        c = d[tag].astype("i4")
        cols.extend((width + c[:, -1], width + 32 + c[:, :11]))
        val.extend([1.0] + [1.0 / np.sqrt(11)] * 11)
        width += 64
    ix = np.column_stack(cols)
    ptr = np.arange(0, ix.size + 1, len(val), dtype="i4")
    arr = csr_matrix((np.tile(val, n), ix.ravel(), ptr), shape=(n, width))
    arr.sum_duplicates()
    return arr


def shuffled(n, train):
    rng = np.random.default_rng((611, int(train)))
    idx = rng.permuted(np.broadcast_to(np.arange(11, dtype="i2"), (n, 11)), axis=1)
    return np.column_stack((idx, np.full(n, 11, dtype="i2")))


def fit(x, y):
    y = np.asarray(y, dtype="d")
    rate = y.mean()
    offset = np.log(rate / (1 - rate))
    diag = np.bincount(x.indices, weights=x.data * x.data, minlength=x.shape[1])
    scale = 1.0 / np.sqrt(REG + np.r_[diag, len(y)] * rate * (1 - rate))

    def loss(w):
        v = w * scale
        logit = x @ v[:-1] + v[-1] + offset
        residual = expit(logit) - y
        value = np.logaddexp(0.0, (1.0 - 2.0 * y) * logit).sum() + 0.5 * REG * (v[:-1] @ v[:-1])
        grad = np.r_[x.T @ residual + REG * v[:-1], residual.sum()]
        return value, grad * scale

    ans = minimize(
        loss,
        np.zeros(x.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=900, ftol=2.0e-10, gtol=1.0e-6),
    )
    if not ans.success:
        raise RuntimeError(ans.message)
    v = ans.x * scale
    v[-1] += offset
    return v


def motion(d, tag, book, method, train):
    sequence = d[tag][:, :11]
    if method.startswith("shuffle"):
        perm = shuffled(len(sequence), train)[:, :11]
        sequence = np.take_along_axis(sequence, perm, axis=1)
    if method.endswith("32"):
        # Match the scale of an 11-count bag for the linear time basis.
        n = len(sequence)
        ptr = np.arange(0, n * 11 + 1, 11, dtype="i4")
        z = csr_matrix((np.tile(AGE / np.linalg.norm(AGE), n), sequence.ravel(), ptr), shape=(n, 32))
        z.sum_duplicates()
        return z
    projection = book[tag][sequence]
    drift = (projection * AGE[None, :, None]).mean(1)
    if method in ("slope", "shuffle"):
        return drift
    # Exact expected squared increment under a random permutation is
    # twice the sample variance (with n-1 denominator).
    excess = np.square(np.diff(projection, axis=1)).mean(1) - 2 * projection.var(1, ddof=1)
    return np.column_stack((drift, excess))


def design(d, tag, book, method, transform=None):
    x = sparse_codes(d, tag)
    if method in ("last", "bag"):
        return (x[:, :-32] if method == "last" else x), ()
    a = motion(d, tag, book, method, transform is None)
    if method.endswith("32"):
        transform = (np.zeros(32), np.ones(32))
    else:
        if transform is None:
            transform = a.mean(0), a.std(0).clip(0.01)
        a = csr_matrix(((a - transform[0]) / transform[1]).clip(-5.0, 5.0))
    return hstack((x, a), format="csr"), transform


def estimate(train, test, book, tag, method):
    x, tr = design(train, tag, book, method)
    w = fit(x, train["y"])
    del x
    z, _ = design(test, tag, book, method, tr)
    p = expit(z @ w[:-1] + w[-1])
    return p, w, tr


def readout(train, test, semantic, tag="w", method="slope"):
    """Return one probability per row, in the caller's original row order."""
    if tag not in TAGS or method not in ARMS:
        raise ValueError((tag, method))
    if int(np.max(train["t"])) + 3900 > int(np.min(test["t"])):
        raise ValueError("Calibration labels must mature before evaluation")
    return estimate(train, test, semantic, tag, method)[0]
