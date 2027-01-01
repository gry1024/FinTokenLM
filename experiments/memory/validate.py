"""Predeclared memory contrasts. Evaluation is causal within each half and across halves."""

from __future__ import annotations

import argparse
import json
import resource
import time

import numpy as np

from daily import replay
from feedback import baseline
from local import local, update
from matched import matched
from stage4 import CONTROLS, address, local_control, soft_centers
from stage5 import soft_id
from tape import OUT, PERIODS, ROOT, align, panel, stats

START = int(np.datetime64("2026-02-01", "s").astype("i8"))
REPS = 6000
MAIN = (("w", "local"), ("w", "zsoft"))
FEATURES = (
    "t",
    "p",
    "y",
    "x",
    "z",
    "w",
    "shape",
    "r",
    "risk",
    "vol",
    "i",
    "intensity",
    "d",
    "history",
    "short",
)


def estimate(d):
    t, p, y = d["t"], d["p"], d["y"]
    _, daily, _ = replay(t, p, y)
    delayed = baseline(t, daily, y, half=72, daily=True)
    rapid = baseline(t, daily, y, half=72)
    q = local_control(d, rapid)
    out = dict(raw=p, daily=daily, delayed=delayed, quick=rapid, local=q)
    smooth = soft_centers(d)
    for name in CONTROLS:
        x = smooth[name] if name in smooth else address(d, name)
        out[name] = local(q, update(t, q, y, x), "other")
        if name in ("w", "shape"):
            out["quick." + name] = local(rapid, update(t, rapid, y, x), "other")
            tag = "book" if name == "w" else "shape"
            z = soft_id(d, tag)
            out[name + "soft"] = local(q, update(t, q, y, z), "other")
            one = np.eye(32, dtype="f")[d[name][..., -1]]
            out[name + "reset"] = local(q, update(t, q, y, one, reset=True), "other")
    grouped, exposure = matched(t, q, y, d["w_id"][..., -1])
    out.update(grouped)
    return out, exposure


def contrast(loss, base, t, full=False):
    c = stats.paired(loss, base, t, blocks=(24, 168, 336) if full else (168,), reps=REPS)
    r = c["blocks"]["168"]
    result = dict(
        n=c["n"], delta=c["absolute"], pct=c["percent"], ci=r["percent"], p=r["p"], wins=c["wins"]
    )
    if full:
        month = t.astype("datetime64[s]").astype("datetime64[M]")
        gain = []
        for m in np.unique(month):
            ix = month == m
            gain.append(100 * np.nansum(base[ix] - loss[ix]) / np.nansum(base[ix]))
        result.update(
            months=gain,
            short=c["blocks"]["24"]["percent"],
            long=c["blocks"]["336"]["percent"],
            leaveOne=c["loo"],
            absolute=r["absolute"],
        )
    return result


def utility(p, y):
    false = (p >= 0.2) & (y == 0)
    miss = (p < 0.2) & (y == 1)
    return false + 4.0 * miss


def summarize(d, out, meta, mask):
    t = d["t"][mask]
    y = d["y"][mask]
    p = {k: v[mask] for k, v in out.items()}
    loss = {k: (v - y) ** 2 for k, v in p.items()}
    result = dict(
        start=t[0],
        end=t[-1],
        n=y.size,
        assets=d["assets"],
        hours=len(t),
        events=int(y.sum()),
        brier={k: v.mean() for k, v in loss.items()},
    )
    tests = list(MAIN) + [
        ("daily", "raw"),
        ("quick", "daily"),
        ("delayed", "daily"),
        ("quick", "delayed"),
        ("local", "quick"),
        ("w", "daily"),
        ("w", "raw"),
        ("quick.w", "quick"),
        ("quick.shape", "quick"),
        ("w", "shape"),
        ("w", "manual"),
        ("w", "trade"),
        ("w", "wsoft"),
        ("w", "wreset"),
        ("exact", "nearP"),
        ("exact", "mix"),
    ]
    pairs = {a + "/" + b: contrast(loss[a], loss[b], t, (a, b) in MAIN) for a, b in tests}
    tests = [pairs[a + "/" + b] for a, b in MAIN]
    for c, v in zip(tests, stats.holm([c["p"] for c in tests])):
        c["holm"] = v
    result["pairs"] = pairs
    result["vsLocal"] = {
        k: contrast(v, loss["local"], t) for k, v in loss.items() if k != "local"
    }
    high = p["raw"] >= 0.2
    result["high"] = {
        key: contrast(np.where(high, loss[key], np.nan), np.where(high, loss["local"], np.nan), t)
        for key in ("w", "shape", "zsoft")
    }
    mass = meta["mass"][mask]
    delta = p["w"] - p["local"]
    f = utility(p["w"], y)
    g = utility(p["local"], y)
    result["use"] = dict(
        aboveOne=int((abs(delta) > 0.01).sum()),
        rms=np.mean(delta**2) ** 0.5,
        meanAbs=np.mean(abs(delta)),
        effectiveMass=np.quantile(mass, [0.05, 0.5, 0.95]),
        alertChanges=int(((p["w"] >= 0.2) != (p["local"] >= 0.2)).sum()),
        adds=int(((p["w"] >= 0.2) & (p["local"] < 0.2)).sum()),
        expenseW=int(f.sum()),
        expenseBaseline=int(g.sum()),
        contrast=contrast(f, g, t),
    )
    return result


def fmt(x):
    if isinstance(x, np.ndarray):
        return fmt(x.tolist())
    if isinstance(x, dict):
        return {k: fmt(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [fmt(v) for v in x]
    if isinstance(x, np.generic):
        return fmt(x.item())
    if isinstance(x, float):
        return round(x, 10)
    return x


def run(check=False):
    count = 6 if check else 12
    start = time.monotonic()
    d = panel(count, FEATURES)
    print("read in", round(time.monotonic() - start, 2), flush=True)
    out, meta = estimate(d)
    dev = d["t"] < START
    for filename in ("fourth", "fifth"):
        path = OUT / (filename + ".npz")
        if path.exists():
            with np.load(path) as previous:
                diff = max(np.abs(out[k][dev] - previous[k]).max() for k in previous.files)
                print("first-half reproduction", filename, diff, flush=True)
                assert diff < 2.0e-6
    print("estimated in", round(time.monotonic() - start, 2), flush=True)
    result = dict(development=summarize(d, out, meta, dev))
    if not check:
        result["validation"] = summarize(d, out, meta, ~dev)
    result["addresses"] = {
        m: {k: len(set(v)) for k, v in align(m, PERIODS[0]).items()} for m in PERIODS[:count]
    }
    np.savez(
        OUT / ("first_half.npz" if check else "predictions.npz"),
        t=d["t"],
        assets=d["assets"],
        y=d["y"],
        **out,
        **meta,
    )
    file = "development.json" if check else "results.json"
    (ROOT / file).write_text(json.dumps(fmt(result), allow_nan=False, separators=(",", ":")))
    for name in ("development", "validation"):
        if name not in result:
            continue
        print(name, flush=True)
        for k, v in result[name]["pairs"].items():
            print(k, round(v["pct"], 4), np.round(v["ci"], 4), v["wins"], flush=True)
    print(
        "seconds",
        round(time.monotonic() - start, 2),
        "maxRSS MiB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    run(args.development)
