"""Explore decomposition and width on client only."""

import sys
from time import process_time
import resource
from threadpoolctl import threadpool_limits
import numpy as np
from panel import HERE, H, periods, read, lexicon
from bridge import shift, Contrast, placement
from impulse import estimate, scores, exposure, transmitted, calibrate, SETS, COLS
from develop import write

KEYS = (
    "w",
    "wmean",
    "delta",
    "sequence",
    "soft",
    "shape",
    "random",
    "intensity",
    "relative",
    "direction",
    "past",
    "vol",
    "ratio",
    "count",
    "risk",
    "summary",
    "market",
    "x",
    "z",
    "raw",
    "xw",
    "sign",
    "sign1",
    "sign5",
    "strength",
    *SETS,
)
RATES = (1.0, 2.5, 4.0, 5.5, 7.0, 8.5)


def analyze(m, keys=KEYS, rates=RATES):
    v, u, d = (read("client", m, k) for k in ("fit", "send", "receiver"))
    model = Contrast(v, d)
    profile = lexicon("client", m).d["book"]
    delay = placement(u["t"])
    p, y = d["p"], d["y"]
    null = np.square(y - p).sum()
    out = []
    coefficients = []
    for k in keys:
        spec = estimate(model, v, k, profile)
        score = scores(u, k, profile, spec)
        local = exposure(model, spec)
        projection = score[H:].mean(1)[:, None]
        stale = score[np.arange(H, len(score)) - delay].mean(1)[:, None]
        band = {
            "exact": projection - local,
            "public": projection,
            "local": -local,
            "stale": stale - local,
        }
        if k in ("x", "z", "raw", "market", "body", "bodyflow", "strength", "xw", "soft"):
            for b in (1, 2, 3, 5):
                centers = calibrate(spec["scores"], b)
                band[f"bits{b}"] = transmitted(score[H:], centers).mean(1)[:, None] - local
        for entry, g in band.items():
            for rate in rates:
                pr = shift(p, g, rate)
                value = np.square(y - pr).sum()
                out.append(
                    dict(
                        month=m,
                        key=k,
                        mode=entry,
                        rate=rate,
                        reference=null,
                        loss=value,
                        gain=100 * (1 - value / null),
                        std=g.std(),
                        count=len(score) - H,
                    )
                )
        if k == "x":
            for j, title in enumerate(COLS):
                ix = 16 * np.arange(4) + j
                w = spec["beta"][ix]
                t = u["x"][H:, :, ix].mean(1) @ w
                value = (
                    100
                    * (
                        np.square(shift(p, band["exact"] - t[:, None], 5.5) - y).sum()
                        - np.square(shift(p, band["exact"], 5.5) - y).sum()
                    )
                    / null
                )
                coefficients.append(
                    dict(
                        month=m,
                        name=title,
                        std=t.std(),
                        drop=value,
                        beta1=w[0],
                        beta3=w[1],
                        beta6=w[2],
                        beta12=w[3],
                    )
                )
    return out, coefficients


def summary(records):
    g = {}
    for item in records:
        key = tuple(item[c] for c in ("key", "mode", "rate"))
        g.setdefault(key, []).append(item)
    answer = []
    for (key, mode, rate), items in g.items():
        ref = sum(z["reference"] for z in items)
        loss = sum(z["loss"] for z in items)
        v = np.array([z["gain"] for z in items])
        answer.append(
            dict(
                key=key,
                mode=mode,
                rate=rate,
                gain=100 * (1 - loss / ref),
                wins=int(sum(v > 0)),
                median=np.median(v),
                low=v.min(),
                high=v.max(),
                std=np.mean([z["std"] for z in items]),
            )
        )
    return answer


if __name__ == "__main__":
    with threadpool_limits(1):
        raw = []
        weights = []
        for m in sys.argv[1:] or periods("client"):
            start = process_time()
            part, b = analyze(m)
            raw += part
            weights += b
            print(m, round(process_time() - start, 2), resource.getrusage(0).ru_maxrss, flush=True)
        rows = summary(raw)
        if len(sys.argv) == 1:
            write(HERE / "impulse_dev.csv", rows)
            write(HERE / "impulse_features.csv", weights)
        for k in KEYS:
            subset = [z for z in rows if z["key"] == k]
            print(
                k,
                " ".join(f"{z['gain']:.3f}" for z in subset if z["rate"] == 5.5),
                " / b",
                max((round(z["gain"], 3), z["rate"]) for z in subset if z["mode"] == "exact"),
            )
