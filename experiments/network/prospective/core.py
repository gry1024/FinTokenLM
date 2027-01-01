"""Shared fixed transforms. No labels or exchange access."""

from __future__ import annotations

import os
import sys
import json
import hashlib
from pathlib import Path

for thread in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[thread] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
FIELD = next(
    q for p in HERE.parents for q in (p, p / "field") if (q / "src/engine/market.py").is_file()
)
sys.path.insert(0, str(FIELD))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD) / _sub)) if (Path(FIELD) / _sub).is_dir() else None
import numpy as np
from scipy.special import logit, expit
from engine.market import BASE, utc, blocks
from engine.codec import AT, assign
from language.lexicon import project
from language.tape import rolling, raw_features, clock

FIRST = utc("2026-12-31T16:00:00Z")
LAST = utc("2027-01-01T06:00:00Z")
PLAN = tuple(range(FIRST, LAST + 1, 3600))
MODELS = ("X", "W", "B5", "Equal", "Count", "B", "D5", "B_hub", "B_silence")
PAIRS = (("B5", "X"), ("W", "X"), ("B5", "Equal"))
WEIGHTS = HERE / "weights.npz"
LEDGER = HERE / "ledger"


def read(path):
    return json.loads(path.read_bytes())


def encode(value):
    return json.dumps(
        value, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    ).encode()


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def features(b, stamps, unit, t, lex):
    """Right-closed block stamps, with trades strictly before t. Return no future data."""
    j = np.searchsorted(stamps, t)
    if j[0] < 287 or not np.array_equal(stamps[j], t) or np.any(np.diff(stamps) != 300):
        raise ValueError("incomplete hourly inputs")
    b = b[j[0] - 287 : j[-1] + 1]
    j = j - j[0] + 287
    x = raw_features(b, unit)[0][j]
    h = ((x - lex["xmean"]) / lex["xsd"]).clip(-5, 5).astype("f")
    z = ((project(h, lex) - lex["center"]) * lex["factor"]).astype("f")
    w = assign(z, lex["book"]).astype("u1")
    amount = b[:, 5] / unit[1]
    aux = []
    for k in (1, 3, 12, 72, 288):

        def total(a):
            return rolling(a, k)[j]

        rv = np.sqrt(total((b[:, 11] / unit[0]) ** 2).clip(0))
        r = total(b[:, 0] / unit[0])
        aux.extend(
            [
                np.log(rv / np.sqrt(k) + 0.06),
                np.log(total(b[:, 4] / unit[2]) / k + 0.1),
                np.sign(r),
                np.arcsinh(r / (rv + 0.1)),
                total(amount * b[:, 6]) / (total(amount) + 0.1),
            ]
        )
    local = np.column_stack(
        [h, z, np.column_stack(aux).astype("f"), clock(t), np.eye(24)[t // 3600 % 24]]
    )
    return dict(local=local, w=w, body=h[:, 4::16], plain=x[:, 4::16].astype(float))


def fixed(plain):
    return np.floor((plain.mean(-1) + 1.6) * 32 / 3.2).clip(0, 31).astype("u1")


def declining(plain):
    return (plain[..., -1] < -1.0e-8).astype("u1")


def nearest(z, centers):
    return np.searchsorted(0.5 * (centers[1:] + centers[:-1]), z).astype("u1")


def broadcast(x, weights):
    """Returns the exact 16 symbols and the five-bit alternatives for the common channel."""
    b = x["body"] @ weights["B.beta"] + weights["B.intercept"]
    ids = nearest(b, weights["B.centers"])
    d = fixed(x["plain"])
    eq = int(np.floor(d.mean() + 0.5))
    count = int(declining(x["plain"]).sum())
    s = weights["B.centers"][ids].mean()
    hub = int(nearest(s, weights["B.hub"]))
    return dict(
        W=x["w"].tolist(),
        B5=ids.tolist(),
        D5=d.tolist(),
        Equal=eq,
        B_hub=hub,
        Count=count,
        B=b.tolist(),
    )


def correct(x, p, message, w):
    """Use only the received numbers, already closed own features and the original V1 forecast."""
    h = np.clip((x - w["mu"]) / w["sd"], -4, 4)

    def bias(k):
        a = w[k + ".local"]
        return a[0] + h @ a[1:]

    def shift(z):
        return expit(logit(p.clip(1e-6, 1.0 - 1e-6)) + np.clip(w["rate"] * z, -1.25, 1.25))

    local = bias("B")
    out = dict(
        X=p,
        W=shift(w["W.table"][message["W"]].mean() - bias("W")),
        B5=shift(w["B.centers"][message["B5"]].mean() - local),
        Equal=shift(w["D.table"][message["Equal"]] - bias("D")),
        Count=shift(w["C.table"][message["Count"]] - bias("C")),
        B=shift(np.mean(message["B"]) - local),
        D5=shift(w["D.table"][message["D5"]].mean() - bias("D")),
        B_hub=shift(w["B.hub"][message["B_hub"]] - local),
        B_silence=shift(-local),
    )
    if tuple(out) != MODELS:
        raise ArithmeticError("model order")
    for key, z in out.items():
        if z.shape != (16,) or not np.all((z >= 0) & (z <= 1)):
            raise ArithmeticError(key)
    return {k: v.tolist() for k, v in out.items()}


class Predictor:
    def __init__(self):
        import torch
        from language.reader import Reader

        torch.set_num_threads(1)
        self.units = read(FIELD / "src/models/units.json")
        self.reader = Reader(self.units, arms=("raw",), device="cpu")
        with np.load(WEIGHTS, allow_pickle=False) as f:
            self.weights = dict(f)

    def panel(self, t, tape):
        values = []
        for s, g in tape.items():
            b, stamps = blocks(g)
            h = features(b, stamps, self.units[s], np.asarray([t]), self.reader.lex.d)
            values.append(h)
        return {k: np.concatenate([h[k] for h in values]) for k in values[0]}

    def issue(self, t, send, receive):
        if list(send) != BASE or set(send) & set(receive) or len(receive) != 16:
            raise ValueError("non-disjoint roster")
        for g in [*send.values(), *receive.values()]:
            if not np.array_equal(g[:, 0], np.arange(t // 15 - 6000, t // 15)):
                raise ValueError("25 hours ending at origin needed")
        left = self.panel(t, send)
        right = self.panel(t, receive)
        raw = self.reader.forecast(receive)
        if raw["origin"] != t or list(receive) != raw["assets"].tolist():
            raise ValueError("reader order or clock")
        if not np.array_equal(right["w"], raw["context"][:, -1, 3]):
            raise ArithmeticError("V1 lexicon mismatch")
        msg = broadcast(left, self.weights)
        p = correct(right["local"], raw["raw"][:, AT].astype(float), msg, self.weights)
        return dict(origin=t, assets=list(receive), senders=list(send), message=msg, p=p)
