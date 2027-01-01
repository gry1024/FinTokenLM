"""Within-block order information from public 15-second trade aggregates.

An optional richer input, not given to the original learned 32-word comparison.
Only additive quantities and ordered OHLC values available in both the trade
archive and the production feed are used here.
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import utc, CACHE, SOURCE, NEW, HOME, cells, save
from language.tape import rolling
from engine.fields import series

PATH = CACHE / "innovation"


def history(sym, family="dev"):
    segments = []
    previous = None
    if family == "dev":
        for j in range(8, 12):
            begin = utc(f"2026-{j:02d}-01")
            end = utc(f"2026-{j + 1:02d}-01")
            file = HOME / f"{sym}USDT-trades-2026-{j:02d}.bin"
            raw = np.fromfile(file, "<f8").reshape(-1, 14)
            g = cells(raw, begin, end, previous)
            previous = float(g[-1, 4])
            segments.append(g)
    elif family == "blind":
        for j in range(1, 31):
            with np.load(CACHE / "market" / f"{sym}-2026-12-{j:02d}-cells.npz") as z:
                segments.append(z["g"])
    else:
        raise ValueError(family)
    return np.vstack(segments)


def order(g, u):
    """32 path descriptors at the current block, and their trailing one-hour averages."""
    vol, amt, num = u
    r = np.diff(np.log(g[:, 4]), prepend=np.log(g[0, 4])).reshape(-1, 20) * 1.0e4 / vol
    n = (g[:, 5] / num).reshape(-1, 20)
    q = (g[:, 6] / amt).reshape(-1, 20)
    f = (g[:, 7] / amt).reshape(-1, 20)
    span = (np.log(g[:, 2] / g[:, 3]) * 1.0e4 / vol).reshape(-1, 20)

    def tot(a):
        return np.sum(a, axis=1)

    def inner(a, b):
        return tot(a * b)

    def dot(a, b):
        return inner(a, b) / np.sqrt((inner(a, a) + 1.0e-5) * (inner(b, b) + 1.0e-5))

    def end(a):
        return tot(a[:, -4:]) / (tot(a) + 0.02)

    def asym(a):
        w = np.linspace(-1.0, 1.0, 20)
        return tot(a * w) / (tot(np.abs(a)) + 0.02)

    rr = r * r
    abs_r = np.abs(r)
    v2 = tot(rr) + 1.0e-5
    sigma = np.sqrt(v2)
    den = tot(q) + 1.0e-4
    h = np.arange(r.shape[0])
    peak = np.argmax(rr, axis=1)
    out = {}

    def add(key, y):
        out[key] = y

    add("rv_end", end(rr))
    add("count_end", end(n))
    add("amt_end", end(q))
    add("ret_end", tot(r[:, -4:]) / (sigma + 0.05))
    add("flow_end", tot(f[:, -4:]) / den)
    add("rv_age", asym(rr))
    add("count_age", asym(n))
    add("flow_shift", asym(f))
    add("peak_location", peak / 19)
    add("peak_move", r[h, peak] / (sigma + 0.05))
    add("peak_count", n[h, peak] / (tot(n) + 0.03))
    add("count_cluster", inner(n, n) / (tot(n) ** 2 + 0.002))
    add("amt_cluster", inner(q, q) / (den**2 + 0.002))
    add("downside", tot(rr * (r < 0)) / v2)
    add("quarticity", tot(rr**2) / v2**2)
    add("flip", inner(r[:, 1:], r[:, :-1]) / v2)
    add("lag2", inner(r[:, 2:], r[:, :-2]) / v2)
    add("trend", tot(r) / (sigma + 0.05))
    add("end_trend", asym(r))
    add("signed_move", dot(f, r))
    add("impact_lead", dot(f[:, :-1], r[:, 1:]))
    add("impact_lag", dot(f[:, 1:], r[:, :-1]))
    add("flow_repeat", dot(f[:, 1:], f[:, :-1]))
    add("repeat", dot(n[:, 1:], n[:, :-1]))
    add("size_to_move", dot(q, abs_r))
    add("speed_to_move", dot(n, abs_r))
    add("quiet_turnover", tot(q * (r == 0)) / den)
    add("stuck", tot((n > 0) & (r == 0)) / 20)
    add("tail_silence", np.argmax((r[:, ::-1] != 0), axis=1) / 20 + (sigma < 0.004))
    add("span", np.log((tot(span) + 0.1) / (tot(abs_r) + 0.1)))
    add("tick", np.log((0.1 + tot(abs_r)) / (1.0 + tot(r != 0))))
    add("impact", np.log((0.1 + sigma) / (0.1 + np.sqrt(tot(n)))))
    a = np.column_stack(list(out.values()))
    b = np.column_stack([rolling(z, 12) / 12 for z in a.T])
    return np.column_stack([a, b]).astype("f"), list(out) + [k + "_hour" for k in out]


def build(family):
    dest = PATH / family
    for i, s in enumerate(SOURCE if family == "dev" else NEW):
        path = dest / (s + ".npz")
        if path.exists():
            continue
        g = history(s, family)
        b, t, u = series(s, "slices" if family == "dev" else family)
        x, names = order(g, u)
        if not np.array_equal(g[19::20, 0] * 15 + 15, t):
            raise ValueError("different origin calendar")
        save(path, t=t, x=x, fields=np.array(names))
        if i % 6 == 0:
            print(i, s, x.shape, flush=True)
        del g


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "dev")
