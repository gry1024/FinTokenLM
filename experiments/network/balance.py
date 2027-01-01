"""A small, balanced study on the original year. Only the client set is accessible."""

import numpy as np
from threadpoolctl import threadpool_limits
from time import process_time
from panel import HERE, H, periods, read, lexicon
from bridge import Contrast, shift
from impulse import estimate, scores, transmitted, calibrate, exposure
from develop import write
from study.stats import paired

SOURCES = (
    "w",
    "wmean",
    "delta",
    "sequence",
    "soft",
    "shape",
    "random",
    "vol",
    "relative",
    "direction",
    "past",
    "summary",
    "market",
    "z",
    "x",
    "raw",
    "sign5",
    "same",
    "body",
    "direct",
    "direct1",
    "direct3",
    "direct5",
    "positive",
    "negative",
    "unsigned",
    "market_balanced",
    "nondirectional",
    "direct5+wmean",
    "body+wmean",
    "x+wmean",
    "x+w",
    "z+wmean",
    "x+z",
    "x+market",
    "x+market+wmean",
    "x+z+wmean",
)
BITS = {"x", "z", "body", "market", "direct5+wmean", "x+wmean", "x+market", "x+market+wmean", "x+z"}


def adjusted(v, u, d, profile, keys=SOURCES):
    model = Contrast(v, d)
    p = d["p"]
    rate = np.pi / (np.sqrt(3) * np.std(model.e))
    variants = {"base": p}
    state = {}
    for key in keys:
        spec = estimate(model, v, key, profile)
        s = scores(u, key, profile, spec)[H:]
        local = exposure(model, spec)
        exact = s.mean(1)[:, None] - local
        variants[key] = shift(p, exact, rate)
        if key in BITS:
            for bits in (1, 2, 3, 5) if key == "x" else (5,):
                centers = calibrate(spec["scores"], bits)
                t = transmitted(s, centers).mean(1)[:, None]
                variants[key + "#" + str(bits)] = shift(p, t - local, rate)
        if key in ("x", "wmean", "body", "direct5"):
            state[key] = exact
            variants[key + "_public"] = shift(p, s.mean(1)[:, None], rate)
            variants[key + "_quiet"] = shift(p, -local, rate)
    return variants, state, rate


def run():
    predictions = []
    times = []
    for m in periods("client"):
        tick = process_time()
        v, u, d = (read("client", m, k) for k in ("fit", "send", "receiver"))
        q, delta, rate = adjusted(v, u, d, lexicon("client", m).d["book"])
        losses = {k: np.square(v - d["y"]) for k, v in q.items()}
        times.append(d["t"])
        predictions.append(losses)
        print(m, round(rate, 2), round(process_time() - tick, 2), flush=True)
    t = np.concatenate(times)
    costs = {k: np.concatenate([r[k] for r in predictions]) for k in predictions[0]}
    pairs = []
    for key, value in costs.items():
        if key == "base":
            continue
        for control in ("base", "direct5", "x"):
            z = paired(value, costs[control], t, blocks=(168,))
            ci = z["blocks"]["168"]["percent"]
            item = dict(
                key=key,
                control=control,
                gain=z["percent"],
                lower=ci[0],
                upper=ci[1],
                positive=sum(r[key].sum() < r[control].sum() for r in predictions),
                winners=z["wins"],
            )
            pairs.append(item)
            if control == "base":
                print(
                    key,
                    *[round(item[j], 3) for j in ("gain", "lower", "upper")],
                    item["positive"],
                    item["winners"],
                )
    write(HERE / "balanced_dev.csv", pairs)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
