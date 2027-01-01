"""Receiving another venue's risk estimate on an identical physical target.

No fit on the eleven Bybit series. The primary comparison and fixed 1/2
weight are in docs/跨所方案.md. All methods for a recipient use one mask.
"""

from __future__ import annotations
import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import GATE, CACHE, save
from engine.runtime import Engine
from engine.fields import values, series, targets
from engine.codec import GRID, AT
from exp.other_exchange import DIR, SYMBOLS
from exp.byte_controls import q8
from study.stats import write, scores, paired, prob_scores, holm, calibration
from study.evidence import definition

DEST = CACHE / "evaluation" / "venues"


def intervals(bad, idx, history=300):
    # bad also invalidates the next return's starting price. Reserve an
    # additional closed block before the full 25-hour observation.
    s = np.r_[0, np.cumsum(bad)]
    return (s[idx + 14] - s[idx - history]) == 0


def units(sym):
    with np.load(DIR / f"{sym}-08.npz") as z:
        b = z["b"][12:]
        bad = z["bad"][12:] | z["bad"][11:-1]
    u = np.median(b[~bad][:, [11, 5, 4]], axis=0)
    hours = np.linalg.norm(b[:, 11].reshape(-1, 12), axis=1)[~bad.reshape(-1, 12).any(1)]
    u[0] = max(0.05, u[0], 0.5 * np.median(hours) / np.sqrt(12))
    u[1:] = np.maximum(u[1:], 1.0)
    return u


def regrid(law, remote_unit, local_unit):
    if local_unit == remote_unit:
        return law
    # Probability mass at x in the source appears at x*src/dst.
    # P(Y>g) therefore uses the step immediately to the left or at g*dst/src.
    x = GRID * local_unit / remote_unit
    k = np.searchsorted(GRID, x, side="right") - 1
    z = law[:, k].copy()
    z[:, -1] = 0
    return z


def clock():
    _, a, b = definition("blind", "client")
    return np.arange(a, b - 3899, 3600)


def feed(engine, b, t, u, ix):
    x, names, _ = values(b, t, u)
    if names != engine.names:
        raise ValueError("schema")
    results = engine.run(x[ix])
    y = targets(b, ix, u)[:, 0] / GATE
    v = np.column_stack([np.sum(b[ix[:, None] + np.arange(-11, 1), i], axis=1) for i in (4, 5)])
    return results, y, v


def compare(a, b):
    local, y, v, u = a
    remote, _, v2, u2 = b
    loc = local["curves"]["trade"]
    other = {k: regrid(z, u2[0], u[0]) for k, z in remote["curves"].items()}
    source = other["trade"]
    table = {
        "local": loc,
        "other": source,
        "mean": (loc + source) / 2,
        "word": (loc + other["word"]) / 2,
        "candle": (loc + other["candle"]) / 2,
        "har": (loc + other["har"]) / 2,
        "local_word": local["curves"]["word"],
        "local_candle": local["curves"]["candle"],
        "both_words": (local["curves"]["word"] + other["word"]) / 2,
        "other_word": other["word"],
    }
    z = dict(
        y=y,
        local_trades=v[:, 0],
        other_trades=v2[:, 0],
        notional=v[:, 1],
        other_notional=v2[:, 1],
        sent=remote["ids"],
        real_unit=np.full_like(y, u[0]),
        src_unit=np.full_like(y, u2[0]),
    )
    for name, law in table.items():
        z["p__" + name] = law[:, AT]
        for k, m in scores(law, y).items():
            z[k + "__" + name] = m
    for name, preserve in [("byte", False), ("byte_cut", True)]:
        # Numeric message tailored to this recipient's single fixed gate.
        p = (loc[:, AT] + q8(source[:, AT], preserve) / 255.0) / 2
        z["p__" + name] = p
        for k, m in prob_scores(p, y).items():
            z[k + "__" + name] = m
    return z


def issue(engine, sym):
    b, t, u = series(sym, "blind")
    with np.load(DIR / f"{sym}-12.npz") as stream:
        rb, rt, bad = stream["b"], stream["t"], stream["bad"]
        audit = json.loads(str(stream["meta"]))["minute_check"]
    ref = clock()
    ix = np.searchsorted(t, ref)
    j = np.searchsorted(rt, ref)
    if not np.array_equal(t[ix], rt[j]) or not np.array_equal(t[ix], ref):
        raise ValueError("time grid")
    mask = intervals(bad, j)
    capital = (*feed(engine, b, t, u, ix), u)
    local = units(sym)
    samples = {}
    for scheme, unit in [("same", u), ("own", local)]:
        bybit = (*feed(engine, rb, rt, unit, j), unit)
        for name, x, w in [("Bybit", bybit, capital), ("Binance", capital, bybit)]:
            samples[scheme + "_" + name] = compare(x, w)
    cover = dict(kept=int(mask.sum()), bad_bars=int(bad.sum()), audit=audit, binance=u, bybit=local)
    return mask, samples, cover


PAIRS = [
    ("mean", "local"),
    ("word", "mean"),
    ("other", "local"),
    ("word", "local"),
    ("candle", "local"),
    ("word", "candle"),
    ("byte", "local"),
    ("word", "byte"),
    ("both_words", "mean"),
    ("local_word", "local"),
    ("other_word", "other"),
    ("mean", "candle"),
]


def analyze(t, mask, d):
    y = d["y"]
    keep = lambda m: np.where(mask, m, np.nan)

    def by_col(m):
        return np.nanmean(keep(m), axis=0)

    fields = [k[3:] for k in d if k.startswith("p__")]
    out = dict(
        orders=int(mask.sum()),
        above=int(((y > 1) & mask).sum()),
        events=by_col(y > 1),
        kept=mask.sum(0),
        local_trades=np.nanmedian(keep(d["local_trades"]), axis=0),
        other_trades=np.nanmedian(keep(d["other_trades"]), axis=0),
        models={},
        pairs={},
    )
    for name in fields:
        p = d["p__" + name]
        active = (p >= 0.2) & mask
        report = {
            k.split("__")[0]: float(np.nanmean(keep(v))) for k, v in d.items() if k.endswith("__" + name)
        }
        report.update(
            brier_asset=by_col(d["brier__" + name]),
            alert=int(active.sum()),
            tp=int((active & (y > 1)).sum()),
            calibration=calibration(p[mask], y[mask]),
        )
        out["models"][name] = report
    days = t // 86400
    for left, right in PAIRS:
        r = out["pairs"][left + "/" + right] = {}
        for k in ("brier", "crps", "tail", "nll"):
            if k + "__" + left not in d or k + "__" + right not in d:
                continue
            a, b = [keep(d[k + "__" + j]) for j in (left, right)]
            z = paired(a, b, t)
            x, ref = np.nansum(a, axis=0), np.nansum(b, axis=0)
            z["asset_gain"] = np.divide((ref - x) * 100.0, ref, out=np.zeros_like(x), where=ref > 0.0)
            gain = [
                100 * (1 - np.nansum(a[days != day]) / np.nansum(b[days != day]))
                for day in np.unique(days)
            ]
            z["omit_one_day"] = [min(gain), max(gain)]
            z["days_positive"] = int(sum(np.nansum((b - a)[days == day]) > 0 for day in np.unique(days)))
            r[k] = z
    test = [out["pairs"][a + "/" + b]["brier"] for a, b in PAIRS[:2]]
    for x, p in zip(test, holm([z["blocks"]["168"]["p"] for z in test])):
        x["holm"] = p
    return out


def run():
    engine = Engine()
    t = clock()
    cases = {}
    masks = []
    meta = {}
    for sym in SYMBOLS:
        m, q, c = issue(engine, sym)
        masks.append(m)
        meta[sym] = c
        for k, data in q.items():
            x = cases.setdefault(k, {})
            for name, v in data.items():
                x.setdefault(name, []).append(v)
    mask = np.stack(masks, axis=1)
    if not mask.any():
        raise ValueError("no matching hours")
    out = dict(assets=SYMBOLS, expected=mask.size, kept=mask.sum(), cover=meta, experiments={})
    for scheme, store in cases.items():
        z = {k: np.stack(v, axis=1) for k, v in store.items()}
        save(DEST / (scheme + ".npz"), t=t, assets=np.asarray(SYMBOLS), valid=mask, **z)
        ans = out["experiments"][scheme] = analyze(t, mask, z)
        print(scheme, mask.sum(), ans["above"], flush=True)
        for name in ("mean/local", "word/mean", "word/local", "word/byte", "other/local", "word/candle"):
            b = ans["pairs"][name]["brier"]
            print(
                name,
                "%.5f" % b["percent"],
                np.round(b["blocks"]["168"]["percent"], 3),
                b["wins"],
                flush=True,
            )
    write(DEST / "summary.json", out)


if __name__ == "__main__":
    run()
