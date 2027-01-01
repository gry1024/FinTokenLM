"""Build sparse corrections from archived 15-second closes and integer trade counts.

This file only reads local history. score.py consumes the packaged corrections
without requiring that archive. No reader, training labels or forecasts are changed.
"""
from pathlib import Path
import argparse
import base64
import gzip
import json
import os
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from proof.read import load
from meaning.read import DATA, GROUPS

HOME = Path(os.environ.get("QL_DATA", Path.home() / ".cache/quantllm")) / "field"
AUDITS = ("blind", "corpus", *GROUPS)
WINDOWS = ((1, 0), (3, 0), (12, 1))
CUTS = np.array([35, 66, 100, 175, 300], dtype="i8")
# The December concordance uses these five labels plus an independent absolute risk bit.
CORPUS = np.array([48, 55, 58, 62, 64], dtype="i4")


def corpus():
    data = (ROOT/"site/data/corpus.js").read_text().strip()
    payload = json.loads(data.split("=", 1)[1].rstrip(";"))
    d = json.loads(gzip.decompress(base64.b64decode(payload)))

    def decode(key):
        col = d[key]
        raw = base64.b64decode(col["bytes"])
        return np.frombuffer(raw, dtype=col["dtype"]).reshape(col["shape"])

    t = np.arange(d["start"], d["end"]+1, 300)
    bits = decode("labels").T.ravel()
    labels = ((bits[:, None] >> np.arange(6)) & 1).astype("u1")
    names = d["assets"]
    return names, np.repeat(t, len(names)), np.tile(np.arange(len(names)), len(t)), labels


def original(group):
    if group == "corpus":
        return corpus()
    meta, _ = load(group)
    with np.load(DATA / ("december.npz" if group == "blind" else group+".npz")) as d:
        return meta["assets"], d["t"].astype("i8"), d["asset"], np.unpackbits(d["labels"], axis=1, count=66)


def read(group, market, month):
    """Return five-minute blocks, their end times, observed closing prices, and units."""
    if group in ("blind", "corpus"):
        with np.load(HOME / "blind" / (market+".npz")) as f:
            b, t = f["b"], f["t"]
        with np.load(HOME / "slices" / (market+".npz")) as f:
            u = np.asarray(json.loads(str(f["description"]))["scale"])
        cells = []
        for path in sorted((HOME / "market").glob(market+"-2026-12-??-cells.npz")):
            with np.load(path) as f:
                cells.append(f["g"])
        g = np.vstack(cells)
        skip = 0
        prev = []
    else:
        def blocks(m):
            with np.load(HOME/group/"blocks"/f"{market}-{m}.npz") as f:
                return f["b"], f["t"], f["end"].item()

        history, _, _ = blocks(month-4)
        u = np.median(history[1:, [11, 5, 4]], axis=0)
        h = np.linalg.norm(history[12:, 11].reshape(-1, 12), axis=1)
        u[0] = max(u[0], .05, .5*np.median(h)/np.sqrt(12))
        u[1:] = np.maximum(u[1:], 1.)
        last, previous_t, previous_close = blocks(month-1)
        b, t, _ = blocks(month)
        b = np.vstack([last[-12:], b])
        t = np.r_[previous_t[-12:], t]
        prev = np.r_[np.full(11, np.nan), previous_close]
        skip = 12
        with np.load(HOME/group/"cells"/f"{market}-{month}.npz") as f:
            g = f["g"]

    np.testing.assert_array_equal(g[19::20, 0]*15+15, t[skip:])
    np.testing.assert_array_equal(g[:, 5].reshape(-1, 20).sum(1), b[skip:, 4])
    if np.any(np.diff(t) != 300) or not np.all(b[:, 4] == np.rint(b[:, 4])):
        raise ValueError("time gap or fractional trade count")
    close = np.r_[prev, g[19::20, 4]]
    return b, t, close, u


def rebuild(b, ix, close, u, old, concordance):
    """Keep price and count thresholds exact. Audit the other labels in double precision."""
    assert np.min(ix) >= 11 and np.max(ix)+13 < len(b)
    count = b[:, 4].astype("i8")
    past = ix[:, None] + np.arange(-11, 1)
    previous_n = count[past].sum(1)
    previous_v = np.linalg.norm(b[past, 11]/u[0], axis=1)/np.sqrt(12)
    # Twice the median is an integer, including when the sample size is even.
    twice = int(2*u[2])
    assert twice == 2*u[2]
    new = old.copy()
    flat, empty, fixed, hits, other = (np.zeros(66, "i8") for _ in range(5))
    evidence, diagnostic = [], []
    delta = np.zeros(3, "i8")
    for h, (k, gap) in enumerate(WINDOWS):
        if concordance and k != 12:
            continue
        start, end = ix+gap, ix+gap+k
        c0, c1 = close[start], close[end]
        assert np.all((c0>0) & (c1>0))
        ff = start[:, None] + np.arange(1, k+1)
        future_n = count[ff].sum(1)
        # Compare 100*(60*F + 6*k*U) to cut*(5*k*B + 6*k*U), where U=2u.
        left = 100*(60*future_n + 6*k*twice)
        right = 5*k*previous_n + 6*k*twice
        assert np.all(left >= 0) and np.all(right > 0)

        def check(local, lhs, rhs, exact=False):
            col = 22*h + local
            if concordance and col not in CORPUS:
                return
            j = int(np.flatnonzero(CORPUS==col)[0]) if concordance else col
            pred = lhs > rhs
            changed = np.flatnonzero(old[:, j] != pred)
            hits[col] = np.count_nonzero(pred)
            if exact:
                flat[col] = np.count_nonzero(lhs == rhs)
                fixed[col] = len(changed)
                new[:, j] = pred
                if len(changed):
                    # Store direct source operands, sufficient to verify each changed decision.
                    evidence.append(np.column_stack([changed, np.full(len(changed), j),
                        lhs[changed], rhs[changed], previous_n[changed], future_n[changed],
                        np.full(len(changed), twice)]))
            else:
                other[col] = len(changed)
                if len(changed):
                    diagnostic.append(np.column_stack([
                        changed, np.full(len(changed), j), lhs[changed], np.full(len(changed), rhs)
                    ]))

        for j, value in enumerate(CUTS):
            check(8+j, left, value*right, True)
        check(14, c1, c0, True)
        empty[22*h+14] = np.count_nonzero(future_n == 0)
        # The generative score has a separate guard of 1e-5 normalized return units.
        legacy = (b[:, 0]/u[0]).astype("f").astype("d")[ff].sum(1)
        delta[h] = np.count_nonzero((legacy > 1.e-5) != (c1 > c0))
        # Diagnostic only: no replacement of the continuous definitions or monetary amounts.
        rv = np.linalg.norm(b[ff, 11]/u[0], axis=1)
        rf = np.log(c1/c0)*1.e4/u[0]
        value = b[ff, 5]/u[1]
        flow = np.sum(b[ff, 6]*value, axis=1)/(value.sum(1)+.1)
        for j, value in enumerate((.45,.65,.85,1.,1.3,1.6,2.2,3.)):
            check(j, (rv/np.sqrt(k)+.1)/(previous_v+.1), value)
        for j, value in ((13, -.7), (15, .7)):
            check(j, rf/(rv+.1), value)
        for j, value in enumerate((-.3,0.,.3)):
            check(16+j, flow, value)
        for j, value in enumerate((.3,.5,.75)):
            check(19+j, np.max(b[ff, 12], axis=1)/u[0]/(rv+.1), value)
    rows = np.vstack(evidence) if evidence else np.empty((0,7))
    double = np.vstack(diagnostic) if diagnostic else np.empty((0,4))
    return rows, double, new, np.stack((flat, empty, fixed, hits, other)), delta


def build(group):
    names, t, assets, y = original(group)
    months = t.astype("datetime64[s]").astype("datetime64[M]")
    data, diagnostic = [], []
    ledger = np.zeros((5, 66), "i8")
    delta = np.zeros(3, "i8")
    for month in np.unique(months):
        on = np.flatnonzero(months == month)
        for i, name in enumerate(names):
            rows = on[assets[on] == i]
            if not len(rows):
                continue
            b, ends, close, u = read(group, name, month)
            ix = np.searchsorted(ends, t[rows])
            np.testing.assert_array_equal(ends[ix], t[rows])
            changes, double, new, totals, extra = rebuild(b, ix, close, u, y[rows], group=="corpus")
            changes[:, 0] = rows[changes[:, 0].astype(int)]
            double[:, 0] = rows[double[:, 0].astype(int)]
            diagnostic.append(double)
            assert len(changes) == (new!=y[rows]).sum()
            data.append(changes)
            ledger += totals
            delta += extra
        print(group, month, "changes", ledger[2].sum(), flush=True)
    raw = np.vstack(data)
    row, col, left, right, before, after, twice = raw[np.lexsort((raw[:,1], raw[:,0]))].T
    row, col = row.astype("u4"), col.astype("u1")
    more = np.vstack(diagnostic)
    di, dj, dl, dr = more[np.lexsort((more[:,1], more[:,0]))].T
    di, dj = di.astype("u4"), dj.astype("u1")
    np.savez_compressed(HERE/(group+".npz"),
        row=row, col=col, t=t[row].astype("u4"), asset=assets[row].astype("u1"),
        old=y[row,col], new=(left>right).astype("u1"), left=left, right=right,
        before=before.astype("i8"), after=after.astype("i8"), twice=twice.astype("i8"),
        assets=np.asarray(names), n=len(t), tied=ledger[0], no_trades=ledger[1],
        changed=ledger[2], positive=ledger[3], double_diff=ledger[4], guarded_diff=delta,
        alt_row=di, alt_col=dj, alt_t=t[di].astype("u4"), alt_asset=assets[di].astype("u1"),
        alt_old=y[di,dj], alt_new=(dl>dr).astype("u1"), alt_left=dl, alt_right=dr)
    print(group, "up", ledger[2,14::22], "count", ledger[2].sum()-ledger[2,14::22].sum(),
          "diagnostic double", {i:int(k) for i,k in enumerate(ledger[4]) if k},
          "guarded", delta, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="*")
    args = ap.parse_args()
    for group in args.groups or AUDITS:
        if group not in AUDITS:
            raise ValueError(group)
        build(group)
