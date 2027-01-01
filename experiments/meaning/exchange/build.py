"""Recreate the single-word cross-venue panel using existing local archives only."""
from __future__ import annotations

from pathlib import Path
import json
import os
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None

import numpy as np
from engine.market import CACHE
from language.lexicon import Lexicon
from language.tape import raw_features
from meaning.ties.build import read as binance_data, rebuild as tie_check

DIR = CACHE / "other"
SCHEMES = ("source", "local", "binance")
ARMS = ("W", "S", "C", "H")
with np.load(ROOT / "experiments/venue/fusion/records.npz") as f:
    CLOCK = f["t"].astype("i8")
    SYMBOLS = f["symbols"].tolist()
    UNITS = {k: f[("bybit" if k == "source" else k) + "_unit"] for k in SCHEMES}


def source(symbol, scheme="source"):
    """Get (five-minute rows, end UTC seconds, exact closing prices, 3 scales).

    'source' and 'local' both read Bybit. 'binance' reads the matched spot tape.
    All target endpoints are five-minute closes. These are the final 15s cells
    reconciled with the official minute archive in exp/other_exchange.py.
    """
    u = UNITS[scheme][SYMBOLS.index(symbol)].copy()
    if scheme == "binance":
        b, t, close, original = binance_data("blind", symbol, None)
        np.testing.assert_array_equal(original, u)
    else:
        with np.load(DIR / (symbol + "-12.npz")) as f:
            b, t = f["b"], f["t"]
            bad = f["bad"]
            files = json.loads(str(f["meta"]))["minutes"]
            assert bad[0] and not bad[1:].any()
        minute = np.asarray([r for name in sorted(files)
                             for r in json.loads((DIR / "minutes" / name).read_bytes())], "d")
        np.testing.assert_array_equal(minute[4::5, 0] / 1000 + 60, t)
        close = minute[4::5, 4]
    np.testing.assert_allclose(np.diff(np.log(close)) * 1.e4, b[1:, 0], rtol=0, atol=1.e-9)
    assert b.dtype == np.float64 and np.all(np.diff(t) == 300)
    assert np.all(b[:, 4] == np.rint(b[:, 4])) and 2*u[2] == int(2*u[2])
    return b, t, close, u


def indices(t):
    i = np.searchsorted(t, CLOCK)
    assert i[0] >= 12 and i[-1] + 13 < len(t) and np.array_equal(t[i], CLOCK)
    return i


def features(b, t, u, i):
    """Inputs only, never read a bar later than the respective forecast origin."""
    last = i[-1] + 1
    x, names = raw_features(b[:last], u)
    d = {"x": x[i]}
    now = i[:, None]
    for key, j, func, dtype in (
        ("moved", 15, np.sum, "u1"), ("active", 14, np.sum, "u1"),
        ("trades", 4, np.sum, "i4"), ("peak_bp", 12, np.max, "d"),
        ("rv_bp", 11, np.linalg.norm, "d")
    ):
        d[key] = np.column_stack([
            func(b[now + np.arange(1-k, 1), j], axis=1) for k in (1, 3, 6, 12)
        ]).astype(dtype)
    n = b[now + np.arange(-11, 1), 4] / u[2]
    v = b[now + np.arange(-11, 1), 11] / u[0]
    d["speed"] = (n[:, -3:].mean(1) + .2) / (n.mean(1) + .2)
    d["rms"] = np.sqrt((v ** 2).mean(1))
    d["rate"] = n.mean(1)
    return d, names


def encode(feat, lex):
    # The second argument is unused in W and S. It would normalize a K-line
    # alternative; no K values or labels are passed to the selected encoders.
    x = feat["x"]
    _, _, _, w, s = lex.encode(x, np.zeros_like(x))
    def bucket(col, q):
        return np.searchsorted(q, col, side="right")
    c = 4 * bucket(feat["moved"][:, -1], [1, 4, 12, 30, 60, 120, 180])
    c += bucket(feat["speed"], [.5, .9, 1.5])
    h = 4 * bucket(feat["rms"], 2. ** np.array([-2, -1, -.5, 0, .5, 1, 2]))
    h += bucket(feat["rate"], [.5, 1., 2.])
    return np.column_stack([w, s, c, h]).astype("u1")


def outcome(b, i, close, u):
    """Evaluate all 66 strict inequalities with real endpoints and integer counts."""
    past = i[:, None] + np.arange(-11, 1)
    scale = np.linalg.norm(b[past, 11] / u[0], axis=1) / np.sqrt(12)
    previous_n = b[past, 4].astype("i8").sum(1)
    twice = int(2 * u[2])
    labels, equal, stats = [], [], []
    for k, gap in ((1, 0), (3, 0), (12, 1)):
        start = i + gap
        end = start + k
        rows = start[:, None] + np.arange(1, k+1)
        n = b[rows, 4].astype("i8").sum(1)
        v = np.linalg.norm(b[rows, 11] / u[0], axis=1)
        power = (v/np.sqrt(k) + .1) / (scale + .1)
        left = 100 * (60*n + 6*k*twice)
        right = 5*k*previous_n + 6*k*twice
        cutoff = right[:, None] * np.array([35, 66, 100, 175, 300], "i8")
        first, last = close[start], close[end]
        direction = np.log(last/first) * 1.e4 / u[0] / (v + .1)
        q = b[rows, 5] / u[1]
        flow = (q * b[rows, 6]).sum(1) / (q.sum(1) + .1)
        jump = b[rows, 12].max(1) / u[0] / (v + .1)
        labels.extend([
            power[:, None] > [.45, .65, .85, 1., 1.3, 1.6, 2.2, 3.],
            left[:, None] > cutoff, np.column_stack([direction > -.7, last > first, direction > .7]),
            flow[:, None] > [-.3, 0., .3], jump[:, None] > [.3, .5, .75],
        ])
        equal.append((left[:, None] == cutoff).sum(0))
        stats.append(np.column_stack([first, last, n, previous_n, scale, v, flow, jump]))
    y = np.column_stack(labels).astype("u1")
    diff, *_, ledger, _guard = tie_check(b, i, close, u, y, False)
    assert len(diff) == 0 and not np.any(ledger[4])
    return y, np.array(equal), np.stack(stats, axis=1)


def compare_binance(columns):
    # Match the labels and predictions of the reference subset before drawing
    # inferences about the second venue. Other arms have no access to these.
    import meaning.ties.build as ties
    names, t, a, y = ties.original("blind")
    with np.load(HERE.parent / "ties/blind.npz") as f:
        y[f["row"], f["col"]] = f["new"]
        y[f["alt_row"], f["alt_col"]] = f["alt_new"]
    ix = np.flatnonzero(np.isin(a, [names.index(s) for s in SYMBOLS]))
    np.testing.assert_array_equal(t[ix], columns["t"])
    np.testing.assert_array_equal(np.asarray(names)[a[ix]], np.asarray(SYMBOLS)[columns["asset"]])
    with np.load(HERE.parent / "data/december.npz") as f, np.load(
        HERE.parent / "challenge/december.npz"
    ) as q:
        packets = np.column_stack([f["codes"][ix, 3:5], q["C"][ix], q["H"][ix]])
        np.testing.assert_array_equal(packets, columns["binance_codes"])
    exact = np.unpackbits(columns["binance_labels"], axis=1, count=66)
    np.testing.assert_array_equal(y[ix], exact)
    print("Binance reference agrees with all labels from both precision corrections")


def stack(seq):
    a = np.stack(seq, axis=1)
    return a.reshape(len(CLOCK) * len(SYMBOLS), *a.shape[2:])


def build():
    lex = Lexicon()
    rows = dict(t=np.repeat(CLOCK, len(SYMBOLS)), assets=np.array(SYMBOLS),
                asset=np.tile(np.arange(len(SYMBOLS), dtype="u1"), len(CLOCK)),
                arms=ARMS, keys=lex.d["fields"])
    for scheme in SCHEMES:
        packets, labels, extras, ties, endpoints = [], [], [], [], []
        for sym in SYMBOLS:
            b, t, close, u = source(sym, scheme)
            ix = indices(t)
            feat, names = features(b, t, u, ix)
            packets.append(encode(feat, lex))
            # Forecast inputs have already been generated at this point.
            y, equal, stats = outcome(b, ix, close, u)
            labels.append(np.packbits(y, axis=1))
            extras.append(feat)
            ties.append(equal)
            endpoints.append(stats)
        prefix = scheme + "_"
        rows[prefix + "codes"] = stack(packets)
        rows[prefix + "labels"] = stack(labels)
        rows[prefix + "active"] = stack([e["active"][:, -1] for e in extras])
        rows[prefix + "units"] = UNITS[scheme]
        rows[prefix + "ties"] = np.stack(ties)
        z = stack(endpoints)
        rows[prefix + "endpoints"] = z[:, :, :4]
        rows[prefix + "continuous"] = z[:, :, 4:]
        if scheme != "binance":
            payload = {k: stack([e[k] for e in extras]) for k in extras[0]}
            np.savez_compressed(HERE / (scheme + ".npz"), t=rows["t"], asset=rows["asset"],
                                assets=SYMBOLS, units=UNITS[scheme], names=names,
                                horizons=[1, 3, 6, 12], **payload)
        print(scheme, len(rows["t"]), "flat", (z[:, :, 0] == z[:, :, 1]).sum(0),
              "empty", (z[:, :, 2] == 0).sum(0), "count ties", np.sum(ties), flush=True)
    assert np.array_equal(rows.pop("local_endpoints"), rows["source_endpoints"])
    compare_binance(rows)
    np.savez_compressed(HERE / "panel.npz", **rows)


if __name__ == "__main__":
    build()
