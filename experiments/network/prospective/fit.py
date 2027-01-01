"""Optional fixed fit on the October–November 2026 training slice. Never opens either live tape."""

from __future__ import annotations
from core import (
    BASE,
    FIELD,
    GATE,
    WEIGHTS,
    LEDGER,
    utc,
    digest,
    read,
    features,
    fixed,
    declining,
    nearest,
)
import numpy as np
from threadpoolctl import threadpool_limits
from engine.market import CACHE, save
from language.lexicon import Lexicon
from dispatch.coding import lloyd


def inputs(lex):
    start, end = utc("2026-10-01"), utc("2026-12-01")
    times = np.arange(start - 168 * 3600, end - 3899, 3600)
    units = read(FIELD / "src/models/units.json")
    bank = []
    fingerprints = []
    for s in BASE:
        path = CACHE / "slices" / f"{s}.npz"
        fingerprints.append(digest(path))
        with np.load(path) as f:
            b, t = f["b"], f["t"]
        if t[-1] != end or t[0] != utc("2026-08-01") + 300:
            raise ValueError("wrong fit period")
        scale = units[s]
        d = features(b, t, scale, times, lex)
        current = times[168:]
        j = np.searchsorted(t, current)
        if not np.array_equal(t[j + 13], current + 3900) or current[-1] + 3900 > end:
            raise ArithmeticError("unmatured training target")
        rv = (b[:, 11] / scale[0]).astype("f").astype(float)
        y = np.linalg.norm(rv[j[:, None] + np.arange(2, 14)], axis=1).astype("f") / GATE
        row = {k: v[168:] for k, v in d.items()}
        level = np.maximum(0, np.exp(row["local"][:, 64 + 66 + 10]) - 0.06) * np.sqrt(12) / GATE
        row["target"] = np.log(y.astype(float) + 0.03) - np.log(level + 0.03)
        bank.append(row)
    return (
        {k: np.stack([x[k] for x in bank], axis=1) for k in bank[0]},
        current,
        np.array(fingerprints),
    )


def peers(a):
    return (a.sum(1, keepdims=True, dtype=float) - a) / (a.shape[1] - 1)


def fit():
    lex = Lexicon().d
    rows, t, hashes = inputs(lex)
    raw = rows["local"].reshape(len(t) * 16, -1)
    mu = raw.mean(0)
    sd = raw.std(0).clip(0.015)
    L = np.column_stack([np.ones(len(raw)), np.clip((raw - mu) / sd, -4, 4)])
    y = rows["target"].ravel()
    penalty = np.r_[0, np.full(L.shape[1] - 1, 0.03)]

    def regress(A, reg):
        return np.linalg.solve(A.T @ A + len(A) * np.diag(reg), A.T @ y)

    b = regress(L, penalty)
    rate = np.pi / (np.sqrt(3) * np.std(y - L @ b))
    out = dict(
        mu=mu,
        sd=sd,
        rate=rate,
        training_days=np.array([t[0], t[-1]]),
        source_sha=hashes,
        units_sha=digest(FIELD / "src/models/units.json"),
        lexicon_sha=digest(FIELD / "src/language/weights/lexicon.npz"),
    )
    arms = dict(
        W=lex["book"][rows["w"]],
        B=rows["body"],
        D=fixed(rows["plain"])[..., None],
        C=declining(rows["plain"])[..., None],
    )
    for k, f in arms.items():
        f = f.astype(float)
        width = f.shape[2]
        m = peers(f).reshape(len(y), width)
        center = m.mean(0)
        sigma = m.std(0).clip(0.015)
        mat = np.column_stack([L, (m - center) / sigma])
        coeff = regress(mat, np.r_[penalty, np.full(width, 0.005 * width)])
        out[k + ".local"] = b - coeff[: len(b)]
        beta = coeff[len(b) :] / sigma
        a = -center @ beta
        scores = f @ beta + a
        if k == "W":
            out["W.table"] = lex["book"] @ beta + a
        elif k == "D":
            out["D.table"] = np.arange(32) * beta[0] + a
        elif k == "C":
            out["C.table"] = np.arange(17) * beta[0] / 16 + a
        else:
            centers = lloyd(scores.ravel(), 32)
            out.update(
                {
                    "B.beta": beta,
                    "B.intercept": a,
                    "B.centers": centers,
                    "B.hub": lloyd(peers(centers[nearest(scores, centers)]).ravel(), 32),
                }
            )
        reconstruction = L @ b + peers(scores).ravel() - L @ out[k + ".local"]
        if not np.allclose(reconstruction, mat @ coeff, atol=1e-10, rtol=0):
            raise ArithmeticError("joint fit decomposition")
    return out


if __name__ == "__main__":
    with threadpool_limits(1):
        out = fit()
        if WEIGHTS.exists():
            with np.load(WEIGHTS) as z:
                for k, v in out.items():
                    if np.asarray(v).dtype.kind in "US":
                        np.testing.assert_array_equal(z[k], v)
                    else:
                        np.testing.assert_allclose(z[k], v, atol=1e-10, rtol=0)
            print("verified existing weights", digest(WEIGHTS))
        elif (LEDGER / "spec.json").exists():
            raise RuntimeError("sealed study: never replace missing weights")
        else:
            save(WEIGHTS, **out)
            print("wrote", WEIGHTS, digest(WEIGHTS))
