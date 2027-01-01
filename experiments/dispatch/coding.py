"""A common 5-bit message for two local readers. No training or test file access."""

from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

PRODUCTS = {
    "project_local23": (2, 3),
    "project_local32": (3, 2),
    "project_local33": (3, 3),
    "project_local55": (5, 5),
}
PARITY = "project_parity"
CONTINUOUS = "project_continuous"
WIDTH = {
    "none": 0,
    "w": 5,
    "shape": 5,
    "exchange": 5,
    "exact_private": 10,
    **{key: sum(bits) for key, bits in PRODUCTS.items()},
    PARITY: 5,
    CONTINUOUS: 64,
    "raw": 64,
}
WEIGHT = (1 / 0.07, 1 / 0.12)
LOGISTIC = ("w", "shape", "exchange", "exact_private", *PRODUCTS, PARITY)
WIDTH.update({name + "_logistic": WIDTH[name] for name in LOGISTIC})


def project(curve, speed, past, gate):
    """Map relative-amplitude exceedance probabilities to the observed absolute alarm.
    past = log(max(trailing hourly volatility, .06) / gate) in normalized units.
    """
    x = np.log([0.45, 0.65, 0.85, 1.0, 1.3, 1.6, 2.2, 3.0])
    u = logit(np.minimum.accumulate(curve, axis=1).clip(1e-6, 1 - 1e-6))
    t = np.log((gate / np.sqrt(12) + 0.1) / (np.exp(past) * gate / np.sqrt(12) + 0.1))
    i = np.searchsorted(x, t).clip(1, 7)
    w = (t - x[i - 1]) / (x[i] - x[i - 1])
    j = np.arange(len(t))
    return np.column_stack([expit(u[j, i - 1] * (1 - w) + u[j, i] * w), speed])


def lloyd(x, k):
    z = np.sort(np.asarray(x, float))
    cs = np.r_[0.0, z.cumsum()]
    c = np.quantile(z, (np.arange(k) + 0.5) / k)
    prev = None
    for _ in range(256):
        cut = np.searchsorted(z, (c[:-1] + c[1:]) * 0.5, side="right")
        if np.array_equal(prev, cut):
            break
        prev = cut
        ix = np.r_[0, cut, len(z)]
        n = np.diff(ix)
        c = np.divide(np.diff(cs[ix]), n, out=c.copy(), where=n > 0)
    return c


def vocabulary(p, side):
    """The two axes use their own local level. No outcomes or asset IDs enter."""
    spec = {}
    for b in (2, 3, 5):
        k = 1 << b
        centers = np.empty((2, 32, k))
        for j in range(2):
            base = lloyd(p[:, j], k)
            for r in range(32):
                z = p[side[:, j] == r, j]
                centers[j, r] = lloyd(z, k) if len(z) >= 4 * k else base
        spec[f"centers{b}"] = centers
    return spec


def messages(d, spec):
    """Return one fixed-width integer for each protocol. No labels."""
    s, p = d["side"], d["p"]
    code = dict(
        none=np.zeros(len(p), "u1"),
        w=d["w"],
        shape=d["shape"],
        exchange=(s.sum(1) % 32).astype("u1"),
        exact_private=d["private"],
    )
    axes = {}
    for b in (2, 3, 5):
        c = spec[f"centers{b}"]
        for j in range(2):
            cuts = (c[j, :, :-1] + c[j, :, 1:]) * 0.5
            axes[j, b] = (p[:, j, None] > cuts[s[:, j]]).sum(1, dtype=np.uint16)
    for name, (a, b) in PRODUCTS.items():
        code[name] = (axes[0, a] << b) + axes[1, b]

    # 8 x 8 ordered pairs, restricted to the 32 with identical parity.
    # Compare only the two admissible minima per row. Ties favor the smaller word.
    best = []
    c = spec["centers3"]
    for parity in (0, 1):
        indices = []
        cost = 0.0
        for j in range(2):
            dist = (c[j, s[:, j], parity::2] - p[:, j, None]) ** 2 * WEIGHT[j]
            idx = dist.argmin(1)
            cost = cost + dist[np.arange(len(p)), idx]
            indices.append(2 * idx + parity)
        word = (indices[0] << 2) + (indices[1] >> 1)
        best.append((word, cost))
    even, e = best[0]
    odd, o = best[1]
    code[PARITY] = np.where((e < o) | ((e == o) & (even < odd)), even, odd).astype("u1")
    return code


def local(name, j, level, word):
    """Only the reader's own known level and one broadcast ID are needed."""
    name = name.removesuffix("_logistic")
    if name == PARITY:
        return word >> 2 if j == 0 else ((word & 3) << 1) + ((word >> 2) & 1)
    if name == "exchange":
        return (word.astype("i4") - level) % 32
    if name in PRODUCTS or name == "exact_private":
        b = 5 if name == "exact_private" else PRODUCTS[name][1]
        return word >> b if j == 0 else word & ((1 << b) - 1)
    return word


def lookup(level, cell, y, prior=128.0):
    """Per-level event rate plus 128 pseudo-observations for each code cell."""
    s = level.astype(int)
    n = np.bincount(s, minlength=32)
    total = np.bincount(s, y, minlength=32)
    ref = np.divide(total, n, out=np.full(32, y.mean()), where=n > 0)
    idx = s * 32 + cell
    events = np.bincount(idx, y, minlength=1024).reshape(32, 32)
    count = np.bincount(idx, minlength=1024).reshape(32, 32)
    prob = np.divide(
        events + prior * ref[:, None],
        count + prior,
        out=np.tile(ref[:, None], (1, 32)),
        where=count + prior > 0,
    )
    return prob, count


def prototype(spec, d):
    """Frozen probability of each local state and received level before calibration.
    Exact private words use their own two specialists. W and shape use the original W
    teacher, accessible to the sender only in the vocabulary month.
    """
    side = d["side"]
    for key, word in messages(d, spec).items():
        if key not in LOGISTIC:
            continue
        teacher = d["specialists"] if key == "exact_private" else d["p"]
        spec["prototype__" + key] = np.stack(
            [
                lookup(side[:, j], local(key, j, side[:, j], word), teacher[:, j], 0.0)[0]
                for j in (0, 1)
            ]
        )


def continuous(level, p, y, count=None):
    """Control with 32 intercepts and one common nonnegative calibration slope."""
    x = logit(p.clip(1e-6, 1 - 1e-6)).ravel()
    s = level.ravel().astype(int)
    y = y.ravel().astype(float)
    w = np.ones(len(x)) if count is None else count.ravel()
    n = np.bincount(s, w, minlength=32)
    mu = np.bincount(s, w * x, minlength=32) / n.clip(1)
    x = x - mu[s]
    p0 = logit((np.bincount(s, w * y, minlength=32) + 0.5) / (n + 1))
    init = np.r_[p0, 1.0]
    prob = expit(p0[s] + x)
    v = w * prob * (1 - prob)
    scale = np.sqrt(1.0 + np.r_[np.bincount(s, v, minlength=32), np.dot(v, x * x)])

    def objective(z):
        par = z / scale
        u = par[s] + par[-1] * x
        e = w * (expit(u) - y)
        diff = par - init
        loss = (w * (np.logaddexp(0.0, u) - y * u)).sum() + 0.5 * np.dot(diff, diff)
        grad = np.r_[np.bincount(s, e, minlength=32), np.dot(e, x)] + diff
        return loss, grad / scale

    result = minimize(
        objective,
        init * scale,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] * 32 + [(0.0, None)],
        options={"ftol": 1e-11, "maxiter": 300},
    )
    if not result.success:
        raise ArithmeticError(result.message)
    par = result.x / scale
    return np.r_[par[:32] - mu * par[-1], par[-1]]


def calibrate(spec, d, y):
    fitted = dict(spec)
    s = d["side"]
    for key, word in messages(d, spec).items():
        fixed = []
        params = []
        calibrated = []
        for j in (0, 1):
            cell = local(key, j, s[:, j], word)
            fixed.append(lookup(s[:, j], cell, y[:, j])[0])
            if key in LOGISTIC:
                proto = spec["prototype__" + key][j]
                freq, n = lookup(s[:, j], cell, y[:, j], 0.0)
                a = np.broadcast_to(np.arange(32)[:, None], proto.shape)
                coef = continuous(a, proto, freq, n)
                params.append(coef)
                calibrated.append(
                    expit(coef[:32, None] + coef[32] * logit(proto.clip(1e-6, 1.0 - 1e-6)))
                )
        fitted["table__" + key] = np.stack(fixed)
        if key in LOGISTIC:
            fitted["coef__" + key] = np.stack(params)
            fitted["table__" + key + "_logistic"] = np.stack(calibrated)
    p = d["p"].astype("f").astype(float)
    fitted["coef"] = np.stack([continuous(s[:, j], p[:, j], y[:, j]) for j in (0, 1)])
    return fitted


def predict(spec, d):
    """Apply frozen readers to observations. Output never includes labels."""
    s = d["side"]
    out = {"side": s.astype("u1")}
    for key, word in messages(d, spec).items():
        out["code__" + key] = word
        cells = [local(key, j, s[:, j], word) for j in (0, 1)]
        for name in [key, key + "_logistic"] if key in LOGISTIC else [key]:
            table = spec["table__" + name]
            out["p__" + name] = np.column_stack([table[j, s[:, j], cells[j]] for j in (0, 1)])
    p = d["p"].astype("f").astype(float)
    coeff = spec["coef"]
    out["p__raw"] = p
    out["p__" + CONTINUOUS] = np.column_stack(
        [
            expit(coeff[j, s[:, j]] + coeff[j, -1] * logit(p[:, j].clip(1e-6, 1 - 1e-6)))
            for j in (0, 1)
        ]
    )
    return out
