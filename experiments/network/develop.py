"""Method development uses only the historical client arm."""

import resource
import csv
import sys
from time import process_time
import numpy as np
from threadpoolctl import threadpool_limits
from panel import read, periods, HERE, lexicon
from bridge import Contrast, common, shift

TYPES = (
    "w",
    "wmean",
    "relative",
    "direction",
    "intensity",
    "past",
    "risk",
    "vol",
    "count",
    "ratio",
    "shape",
    "random",
    "summary",
    "market",
    "z",
    "x",
    "raw",
)
STEPS = ("current", "change", "both", "triple")
GRID = (0.0005, 0.005, 0.05, 0.5)
LINK = (1.0, 2.5, 4.0, 5.5)


def month(
    m, types=TYPES, steps=STEPS, grid=GRID, link=LINK, kind="full", lpen=0.03, objective="change"
):
    source, sender, test = [read("client", m, k) for k in ("fit", "send", "receiver")]
    profile = lexicon("client", m).d["book"]
    p, y = test["p"], test["y"]
    raw = ((p - y) ** 2).sum()
    model = Contrast(source, test, lpen, kind, objective)
    rows = []
    for key in types:
        for mode in steps:
            for reg, train, current, bias in common(
                model, source, sender, key, mode, grid, profile
            ):
                for rate in link:
                    delta = current[:, None] - bias
                    snd = shift(p, delta, rate)
                    score = ((snd - y) ** 2).sum()
                    rows.append(
                        dict(
                            period=m,
                            key=key,
                            mode=mode,
                            reg=reg,
                            rate=rate,
                            raw=raw,
                            loss=score,
                            gain=100 * (1 - score / raw),
                            std=delta.std(),
                        )
                    )
    return rows


def summary(rows):
    groups = {}
    for x in rows:
        k = tuple(x[label] for label in ("key", "mode", "reg", "rate"))
        groups.setdefault(k, []).append(x)
    result = []
    for k, lines in groups.items():
        raw = sum(z["raw"] for z in lines)
        total = sum(z["loss"] for z in lines)
        result.append(
            dict(
                key=k[0],
                mode=k[1],
                reg=k[2],
                rate=k[3],
                gain=100 * (1 - total / raw),
                positive=sum(z["gain"] > 0 for z in lines),
                median=np.median([z["gain"] for z in lines]),
                spread=np.mean([z["std"] for z in lines]),
            )
        )
    return sorted(result, key=lambda r: -r["gain"])


def write(file, rows):
    with open(file, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    with threadpool_limits(1):
        rows = []
        for m in sys.argv[1:] or periods("client"):
            a = process_time()
            rows += month(m)
            print(
                m,
                len(rows),
                round(process_time() - a, 1),
                resource.getrusage(0).ru_maxrss,
                flush=True,
            )
        summary0 = summary(rows)
        if len(sys.argv) == 1:
            write(HERE / "development.csv", summary0)
        for key in TYPES:
            print(next(z for z in summary0 if z["key"] == key))
