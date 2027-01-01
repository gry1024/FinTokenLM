"""Development runs. No other market panel is opened."""

from __future__ import annotations

import numpy as np

from daily import replay
from feedback import adjust, baseline
from keys import memory
from tape import OUT, panel, stats


def report(d, out, base):
    t = d["t"]
    y = d["y"]
    scores = {k: (v - y) ** 2 for k, v in out.items()}
    ref = scores[base]
    for k, s in scores.items():
        if k == base:
            continue
        q = stats.paired(s, ref, t, blocks=(168,), reps=1000)
        diff = out[k] - out[base]
        alignment = np.mean(diff * (y - out[base]))
        price = np.mean(diff * diff)
        slope = alignment / price if price else 0.0
        print(
            f"{k:18} {q['model']:.7f} {q['percent']:7.3f} [{q['blocks']['168']['percent'][0]:6.3f},{q['blocks']['168']['percent'][1]:6.3f}] {q['wins']:2} {slope:6.2f}",
            flush=True,
        )


def run():
    d = panel(6)
    t, p, y = d["t"], d["p"], d["y"]
    _, daily, _ = replay(t, p, y)
    out = dict(raw=p, daily=daily)
    out["exp"] = baseline(t, p, y, fields=("level", "asset"))
    out["clock"] = baseline(t, p, y)
    out["daily.clock"] = baseline(t, p, y, daily=True)
    for h in (6, 24, 72, 336):
        out["bias" + str(h)] = baseline(t, daily, y, half=h)
    report(d, out, "daily")
    q = out["clock"]
    out = dict(clock=q)
    for k in (
        "w",
        "older",
        "shape",
        "i",
        "r",
        "vol",
        "risk",
        "prob",
        "pace",
        "dir",
        "x",
        "z",
        "prior",
        "scalar",
        "avgz",
        "w.bag",
        "shape.bag",
        "r.bag",
        "i.bag",
        "vol.bag",
        "w.slope",
        "shape.slope",
    ):
        out[k] = adjust(t, q, y, memory(d, k), half=336, prior=32.0)
    report(d, out, "clock")
    np.savez(OUT / "first.npz", **out)


if __name__ == "__main__":
    run()
