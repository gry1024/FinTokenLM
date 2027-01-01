"""Extract client-only hourly pre-outcome states from archived V1 data."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIELD = next(
    p
    for ancestor in ROOT.parents
    for p in (ancestor, ancestor / "field")
    if (p / "engine" / "market.py").is_file()
)
sys.path.insert(0, str(FIELD))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD) / _sub)) if (Path(FIELD) / _sub).is_dir() else None
from context.levels import infer, score
from engine.codec import assign
from engine.market import CACHE
from exp.window import PERIODS, calendar
from language.lexicon import Lexicon
from language.tape import prepare, rolling
from study import stats as stats

OUT = CACHE / "lab_memory"
OUT.mkdir(exist_ok=True, parents=True)
PRIMARY = "raw"
LAGS = np.arange(-11, 1)


def issues(series, t, lex, controls):
    b, stamp, u = series
    stop = np.searchsorted(stamp, t[-1]) + 1
    start = np.searchsorted(stamp, t[0]) - 312
    if start < 0 or not np.all(np.diff(stamp[start:stop]) == 300):
        raise ValueError("Need a full historical prefix")
    sl = slice(start, stop)
    raw, k, a, c = prepare(b[sl], stamp[sl], u)
    i = np.searchsorted(stamp[sl], t)
    assert np.array_equal(stamp[sl][i], t)
    current = i[:, None] + LAGS
    rows = current.ravel()
    x, _, z, w, shape = lex.encode(raw[rows], k[rows])

    def series_ids(ids):
        return ids.reshape(-1, 12).astype("u1")

    nowx = raw[i]
    n = a[:, 3].astype(float)
    v = a[:, 0].astype(float)

    def hist(r, h, ds):
        avg = rolling(r**ds, h)[i] / h
        return np.log(avg.clip(0.0) ** (1 / ds) + 0.1)

    prior = np.column_stack(
        [hist(m, h, k) for m, k in ((v, 2), (n, 1)) for h in (1, 3, 12, 72, 288)]
    )
    seq = z.reshape(-1, 12, 66)
    info = {name: score(ctrl, nowx) for name, ctrl in controls.items()}
    output = dict(
        x=x[11::12],
        z=z[11::12],
        avgz=seq.mean(1),
        avgx=x.reshape(-1, 12, 64).mean(1),
        w=series_ids(w),
        shape=series_ids(shape),
        r=series_ids(infer(controls["past"], raw[rows])[0]),
        vol=series_ids(infer(controls["vol"], raw[rows])[0]),
        risk=series_ids(infer(controls["risk"], raw[rows])[0]),
        i=c[rows, 0].reshape(-1, 12),
        intensity=c[rows, 1].reshape(-1, 12),
        d=c[rows, 2].reshape(-1, 12),
        history=prior.astype("f"),
        pvol=info["vol"].astype("f"),
        prisk=info["risk"].astype("f"),
        short=(nowx[:, 59]).astype("f"),
    )
    return output


def book(m):
    return Lexicon(CACHE / "walk" / m / "sequence" / "lexicon.npz")


def controls(m):
    result = {}
    for name in ("past", "vol", "risk"):
        with np.load(CACHE / "combination" / m / (name + ".npz")) as z:
            result[name] = dict(z)
    return result


def month(m):
    with np.load(CACHE / "evaluation" / m / "client-transformer.npz") as d:
        t = d["t"]
        assets = d["assets"]
        p = d["p__" + PRIMARY].astype("d")
        y = (d["y"] > 1.0).astype("d")
    lex = book(m)
    specs = controls(m)
    windows = [issues(calendar(sym, m), t, lex, specs) for sym in assets]
    fields = {k: np.stack([v[k] for v in windows], axis=1) for k in windows[0]}
    with np.load(CACHE / "combination" / m / "client.npz") as z:
        for key, name in [
            ("w", "word"),
            ("shape", "shape"),
            ("r", "past"),
            ("vol", "vol"),
            ("risk", "risk"),
        ]:
            if not np.array_equal(fields[key][:, :, -1], z[name]):
                raise ValueError(f"Archived source mismatch {key}")
    np.savez(OUT / f"{m}.npz", t=t, assets=assets, y=y, p=p, **fields)
    print(m, len(t), len(assets), flush=True)


def align(m, reference):
    """Decode the original issued word in local physical coordinates, then
    quantize this descriptor onto the first month's reference book.
    """
    old = book(m).d
    anchor = book(reference).d
    assert np.array_equal(old["fields"], anchor["fields"])
    profile = (old["profile"] - anchor["center"]) * anchor["factor"]
    shape = (old["shape"] * old["xsd"] + old["xmean"] - anchor["xmean"]) / anchor["xsd"]
    own = controls(m)
    start = controls(reference)
    idx = {
        k: np.abs(own[name]["centers"][:, None] - start[name]["centers"][None, :]).argmin(1)
        for k, name in [("r", "past"), ("vol", "vol"), ("risk", "risk")]
    }
    idx.update(w=assign(profile, anchor["book"]), shape=assign(shape, anchor["shape"]))
    return idx


def panel(count=6, keys=None):
    stack = {}
    assets = None
    for m in PERIODS[:count]:
        f = OUT / f"{m}.npz"
        if not f.exists():
            month(m)
        match = align(m, PERIODS[0])
        with np.load(f) as z:
            if assets is None:
                assets = z["assets"]
            assert np.array_equal(assets, z["assets"])
            for name in z.files:
                if name == "assets" or (keys and name not in keys):
                    continue
                a = z[name]
                stack.setdefault(name, []).append(a)
                if name in match:
                    stack.setdefault(name + "_id", []).append(match[name][a].astype("u1"))
    return dict(assets=assets, **{k: np.concatenate(v) for k, v in stack.items()})


if __name__ == "__main__":
    for m in PERIODS[:6]:
        month(m)
