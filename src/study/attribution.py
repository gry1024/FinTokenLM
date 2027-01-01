"""Attribute the cost of the *change* in a forecast, not just its new score.

For e=y-p0 and d=p1-p0, the gain in Brier is exactly 2*e*d - d*d.
The slope is a retrospective diagnostic only and never used as a blend weight.
"""

from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import CACHE, GATE, iso
from engine.law import survival
from language.tape import PATH
from exp.window import PERIODS
from study.market_results import read
from study.stats import paired, decisive, top, write
from study.calendar_training import SEEDS, ARMS
from study.generative import entries

DEST = CACHE / "interpretation"
CHANNELS = ("past", "past+word", "past+vol", "past+shape", "past+ratio")
V2 = (
    "raw",
    "raw_word",
    "x+delta",
    "x+order",
    "x+U",
    "x+order_soft",
    "raw_shape",
    "raw_soft",
    "base",
    "word",
)


def panel(part, role="client"):
    d = read(part, role, fields={"rv_hour", "count_hour"}, dist=False)
    result = {k: d[k] for k in ("t", "assets", "y", "rv_hour", "count_hour", "period")}
    arms = {k: [] for k in list(ARMS) + ["ar_word", "ar_base", *CHANNELS]}
    for m in PERIODS if part == "history" else ["blind"]:
        if m == "blind":
            with np.load(PATH / "score" / "blind.npz") as z:
                for k in ARMS:
                    arms[k].append(z[k])
            with np.load(PATH / "score" / "blind-ar.npz") as z:
                for k in ("word", "base"):
                    arms["ar_" + k].append(z[k + "_p"])
        else:
            dr = CACHE / "evaluation" / m
            with np.load(dr / f"{role}-transformer.npz") as z:
                for k in ARMS:
                    arms[k].append(z["p__" + k])
            with np.load(dr / f"{role}-ar.npz") as z:
                for k in ("word", "base"):
                    arms["ar_" + k].append(z[k + "_p"])
        with np.load(CACHE / "combination" / m / (role + ".npz")) as z:
            for k in CHANNELS:
                arms[k].append(z["risk__" + k])
    result.update({k: np.concatenate(z) for k, z in arms.items()})
    if part == "blind":
        for k in V2:
            mix = []
            for seed in SEEDS:
                with np.load(CACHE / "innovation" / "scores" / "blind" / f"{k}-{seed}.npz") as z:
                    if not np.array_equal(d["assets"], z["sym"]) or not np.array_equal(d["t"], z["t"]):
                        raise ValueError("order")
                    mix.append(survival(z["pars"], np.log(GATE)).reshape(len(d["assets"]), -1).T)
            result["v2_" + k] = np.mean(mix, axis=0)
    return result


def assign(p1, p0, y, mask):
    v = y[mask].astype(float)
    a = p1[mask]
    b = p0[mask]
    if not len(v):
        return {"n": 0}
    e = v - b
    delta = a - b
    raw = np.mean(e * e)
    signal = 2 * np.mean(e * delta)
    size = np.mean(delta**2)
    return dict(
        n=len(v),
        p0=np.mean(b),
        p1=np.mean(a),
        y=v.mean(),
        brier=raw,
        shift=np.mean(delta),
        rms=np.sqrt(size),
        percent=100 * (signal - size) / raw,
        benefit=100 * signal / raw,
        penalty=100 * size / raw,
        slope=0.5 * signal / size if size > 0 else None,
        absolute=signal - size,
        mean_change=np.mean(np.abs(delta)),
        direction=float(np.mean(delta > 0)),
        drops10=int(((b >= 0.1) & (a < 0.1)).sum()),
        adds10=int(((b < 0.1) & (a >= 0.1)).sum()),
        review10=decisive(a, b, v * 2, 10.0, 1.0),
        review20=decisive(a, b, v * 2, 10.0, 0.5),
    )


def contribution(p1, p0, d, high):
    p1, p0 = p1.astype(float), p0.astype(float)
    y = d["y"] > 1
    orig = d["t"]
    byday, rev = np.unique(orig // 86400, return_inverse=True)
    a = (p1 - y) ** 2
    b = (p0 - y) ** 2
    gain = b - a
    daily = np.bincount(rev, weights=gain.sum(1))
    risks = np.bincount(rev, weights=b.sum(1))
    impulse = np.bincount(rev, weights=np.maximum(d["y"] - 1, 0).sum(1))
    clip = np.array([gain.sum() - x for x in daily]) / (b.sum() - risks) * 100.0
    strongest = np.argsort(impulse)[-5:]
    common = (p0 - y).mean(1) ** 2 - (p1 - y).mean(1) ** 2
    summary = dict(
        common=100 * common.mean() / b.mean(),
        idiosyncratic=100 * (gain.mean() - common.mean()) / b.mean(),
        top_difference=int((top(p1, d["y"]) - top(p0, d["y"])).sum()),
        drop_days=[clip.min(), clip.max()],
        without_top5=100
        * (daily.sum() - daily[strongest].sum())
        / (risks.sum() - risks[strongest].sum()),
        top5=[iso(86400 * i) for i in byday[strongest]],
        biggest=iso(byday[impulse.argmax()] * 86400),
    )
    full = np.ones_like(y, bool)
    for label, mask in [
        ("all", full),
        ("high", high),
        ("normal", ~high),
        ("rise", p1 > p0),
        ("fall", p1 < p0),
        ("big_change", np.abs(p1 - p0) > 0.05),
        ("active", d["count_hour"] > 2),
    ]:
        summary[label] = assign(p1, p0, y, mask)
        if label in ("high", "normal", "all"):
            summary[label]["paired"] = paired(np.where(mask, a, np.nan), np.where(mask, b, np.nan), orig)
    summary["bands"] = []
    limits = [0.0, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.4, 0.6, 0.8, 1.00001]
    for lo, hi in zip(limits, limits[1:]):
        summary["bands"].append(dict(lo=lo, hi=hi, **assign(p1, p0, y, (p0 >= lo) & (p0 < hi))))
    return summary


def report(part, role="client"):
    d = panel(part, role)
    high = d["rv_hour"] > 1.0
    print(part, role, len(d["t"]), int(high.sum()), flush=True)
    pairs = [
        ("word", "base"),
        ("word", "candle"),
        ("word", "raw"),
        ("word", "soft"),
        ("raw_word", "raw"),
        ("ar_word", "ar_base"),
        ("ar_word", "word"),
        ("past+word", "past"),
        ("past+word", "past+vol"),
        ("past+word", "past+shape"),
    ]
    if part == "blind":
        pairs.extend(
            [
                ("v2_" + a, "v2_" + b)
                for a, b in (
                    ("x+delta", "raw"),
                    ("x+order", "raw"),
                    ("x+U", "raw"),
                    ("x+delta", "raw_soft"),
                    ("raw_word", "raw"),
                    ("x+order", "x+U"),
                )
            ]
        )
    out = {}
    for model, base in pairs:
        entry = contribution(d[model], d[base], d, high)
        out[model + "/" + base] = entry
        u = entry["all"]
        print(
            model,
            base,
            "%.3f=%.3f-%.3f slope %.3f high %.3f low %.3f shared %.3f no5 %.3f"
            % (
                u["percent"],
                u["benefit"],
                u["penalty"],
                u["slope"],
                entry["high"]["percent"],
                entry["normal"]["percent"],
                entry["common"],
                entry["without_top5"],
            ),
            flush=True,
        )
    write(DEST / f"{part}-{role}.json", out)


if __name__ == "__main__":
    for part in sys.argv[1:] or ["history", "blind"]:
        report(part)
