"""Representation and strong directional controls, original year only."""

from threadpoolctl import threadpool_limits
from time import process_time
import numpy as np
from panel import HERE, H, periods, read, lexicon, candle_sources
from bridge import Contrast, shift
from impulse import estimate, exposure, scores, calibrate, transmitted
from develop import write
from study.stats import paired

KEYS = (
    "w",
    "wmean",
    "delta",
    "fixed",
    "fixed1",
    "fixed3",
    "fixed5",
    "bar5",
    "one_hour",
    "latest",
    "abs4",
    "sign5",
    "plain",
    "equal",
    "body",
    "minute",
    "candle",
    "x",
    "body+wmean",
    "body+w",
    "body+z",
    "x+wmean",
    "nondirectional",
)
QUANTIZED = (
    "one_hour",
    "latest",
    "plain",
    "equal",
    "body",
    "minute",
    "candle",
    "x",
    "body+wmean",
    "body+w",
    "body+z",
    "x+wmean",
    "nondirectional",
)


def estimate_grid(v, u, d, profile):
    model = Contrast(v, d)
    rate = np.pi / (np.sqrt(3) * np.std(model.e))
    q = {"base": d["p"]}
    for key in KEYS:
        spec = estimate(model, v, key, profile)
        s = scores(u, key, profile, spec)[H:]
        local = exposure(model, spec)

        def predict(a):
            return shift(d["p"], a.mean(1)[:, None] - local, rate)

        q[key] = predict(s)
        if key in QUANTIZED:
            c = calibrate(spec["scores"])
            q[key + "5"] = predict(transmitted(s, c))
    return q


def main():
    times = []
    bank = []
    for m in periods("client"):
        tick = process_time()
        v, u, d = (read("client", m, k) for k in ("fit", "send", "receiver"))
        v.update(candle_sources("client", m, "fit", True))
        u.update(candle_sources("client", m, "send", True))
        q = estimate_grid(v, u, d, lexicon("client", m).d["book"])
        times.append(d["t"])
        bank.append({k: np.square(value - d["y"]) for k, value in q.items()})
        print(m, round(process_time() - tick, 2), flush=True)
    t = np.concatenate(times)
    results = {k: np.concatenate([z[k] for z in bank]) for k in bank[0]}
    report = []
    for key, cost in results.items():
        row = {"key": key}
        for ctrl in ("base", "fixed5", "equal5", "body5", "x5"):
            value = paired(cost, results[ctrl], t, blocks=(168,))
            ci = value["blocks"]["168"]["percent"]
            row.update(
                {
                    ctrl: value["percent"],
                    ctrl + "_lo": ci[0],
                    ctrl + "_hi": ci[1],
                    ctrl + "_markets": value["wins"],
                    ctrl + "_months": sum(z[key].sum() < z[ctrl].sum() for z in bank),
                }
            )
        report.append(row)
        print(
            key,
            *[round(row[k], 3) for k in ("base", "base_lo", "base_hi")],
            row["base_months"],
            row["base_markets"],
        )
    write(HERE / "pressure_dev.csv", report)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
