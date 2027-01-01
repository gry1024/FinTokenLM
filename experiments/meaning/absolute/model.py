"""Jointly fit the same two future events from a word, exact levels, or both.

The sufficient statistics include only entries needed by at least one reader.
No outcome or evaluation row enters design().
"""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "revision" / "results"
GROUPS = ("late", "first")
REG, K = 128.0, 7
ONE = ("W", "S", "C", "H", "G")
EXTRA = ("W", "S", "C", "G")
LEVEL = 1 + 32 + 2 * (K**2 + K)
DIM = LEVEL + 96 * len(EXTRA)
START = {"H": 1, **{a: LEVEL + 96 * i for i, a in enumerate(EXTRA)}}
FIELDS = {"mean": np.array([0]), "L": np.arange(LEVEL)}
for a in ONE:
    offset = START[a]
    FIELDS[a] = np.r_[0, offset:offset + 32]
    if a != "H":
        FIELDS["L+" + a] = np.r_[0:LEVEL, offset:offset + 96]


def packet(group):
    with np.load(SOURCE / (group + ".npz")) as z:
        raw = {k: z[k] for k in ("assets", "asset", "t")}
        ix = [list(z["arms"]).index(a) for a in ONE[:4]]
        raw["code"] = z["codes"][:, ix]
    return raw


def basis(x):
    # Two neighboring nodes interpolate every interior point, in double precision.
    return np.maximum(1 - np.abs((K - 1) * x[:, None] - np.arange(K)), 0)


def grid(u):
    x, y = map(basis, u.T)
    return (x[:, :, None] * y[:, None, :]).reshape(len(x), K**2)


def design(past, unit, gate, code):
    a = past / unit
    b = np.broadcast_to(gate / unit, a.shape)
    u, v = a / (1 + a), b / (1 + b)
    c = np.array([.1, .2])
    d = (a + c) / (a + b + 2 * c)
    rv = (a[:, 0] + .1) / (b[:, 0] + .1)
    g = 4 * np.searchsorted(2. ** np.array([-2, -1, -.5, 0, .5, 1, 2]), rv, side="right")
    # Use integer products for the count ratio (past+.2*unit)/(gate+.2*unit).
    # The hourly unit is 12 times a (possibly half-integer) median count.
    offset = np.asarray(unit[..., 1], dtype="i8")
    left = 5 * past[:, 1].astype("i8") + offset
    right = 5 * np.asarray(gate[..., 1], dtype="i8") + offset
    g += (2 * left >= right).astype(int) + (left >= right) + (left >= 2 * right)
    w, s, key, h = code.T
    n, rows = len(code), np.arange(len(code))
    x = np.zeros((n, DIM))
    x[:, 0] = 1
    x[rows, 1 + h] = 1
    x[:, 33:LEVEL] = np.column_stack([grid(u), grid(d), basis(v[:, 0]), basis(v[:, 1])])
    for col, name in zip((w, s, key, g), EXTRA):
        j = START[name] + col.astype("i4")
        x[rows, j] = 1
        x[rows, j + 32] = 2 * d[:, 0] - 1
        x[rows, j + 64] = 2 * d[:, 1] - 1
    return x


def indices():
    keep = np.zeros((DIM + 2, DIM + 2), bool)
    for col in FIELDS.values():
        j = np.r_[col, DIM, DIM + 1]
        keep[np.ix_(j, j)] = True
    return np.where(np.tril(keep))


def predict(stats, data, fields=FIELDS, supplement=None):
    i, j = indices()
    gram = np.zeros((DIM + 2, DIM + 2))
    gram[i, j] = gram[j, i] = stats
    if supplement is not None:
        i, j, cross = supplement
        gram[i, j] = gram[j, i] = cross
    for name, col in fields.items():
        x = gram[np.ix_(col, col)]
        x += np.diag(np.r_[0., np.full(len(col) - 1, REG)])
        coef = np.linalg.solve(x, gram[col, -2:])
        p = data[:, col] @ coef
        yield name, np.rint(np.clip(p, 0, 1) * 10000) / 10000
