"""Forecast combination and factorial attribution. No retrospective tuning.

All contrasts use the same target for every model. A row contains predictions
for one exchange-clock origin and market. The chronological block resample is
performed after adding the market-level loss differences at each origin.
"""

from __future__ import annotations
import sys, csv, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import ROOT, save
from cohort.results import Experiment, ratio
from study.stats import paired, write, holm

GROUPS = ("client", "cohort", "early")
CHALLENGERS = ("raw", "base", "repeat", "shape", "soft", "raw_word", "candle", "ratio", "vol", "risk")
FOUR = ("base", "word", "raw", "raw_word")
ORDER = ("detached", "v1", "future", "heavy")
TARGET = ROOT / "experiments/opinion/results"


def summary(ex, loss, ref):
    pair = paired(loss, ref, ex.t)
    pair["monthly"] = [ratio(loss[ex.month == i], ref[ex.month == i]) for i in range(ex.nm)]
    pair["assets_gain"] = [ratio(loss[:, i], ref[:, i]) for i in range(loss.shape[1])]
    return pair


def pool(ex):
    db = ex.read("v1")
    db.update(ex.read("same"))
    db.update(ex.read("opinion_repeat"))
    prob = {k: db["p__" + k].astype(float) for k in ("word", *CHALLENGERS)}
    p = prob["raw"]
    y = ex.target
    model = (p + prob["word"]) / 2
    base_loss = np.nanmean((y - p) ** 2)
    parts = {}
    for k, q in prob.items():
        a = q - p
        pr = np.nanmean(a * (y - p))
        diff = np.nanmean(a * a)
        best = np.clip(pr / diff, 0, 1) if diff > 0 else 0.0
        parts[k] = dict(
            paired_brier=np.nanmean((y - (p + q) / 2) ** 2),
            single=np.nanmean((y - q) ** 2),
            target=100 * pr / base_loss,
            disagreement=25 * diff / base_loss,
            gain=100 * (pr - 0.25 * diff) / base_loss,
            hindsight_alpha=best,
            hindsight_best=100 * (2 * best * pr - best**2 * diff) / base_loss,
        )
    pairs = {k: summary(ex, (y - model) ** 2, (y - (p + prob[k]) / 2) ** 2) for k in CHALLENGERS}
    return {"parts": parts, "pairs": pairs}, dict(repeat=prob["repeat"].astype("f"))


def contrasts(ex):
    def branch(k):
        if k in ("v1", "future"):
            z = ex.read(k)
            return {a: (z["p__" + a], z["ipd__" + a]) for a in FOUR}
        out = {}
        for a in FOUR:
            label = k + "_" + a
            z = ex.read("opinion_" + label)
            out[a] = (z["p__" + label], z["ipd__" + label])
        return out

    branches = {k: branch(k) for k in ORDER}
    report = {}
    extra = {}
    for metric in ("brier", "ipd"):

        def cost(k, a):
            p, ipd = branches[k][a]
            return ex.prob(p) if metric == "brier" else ipd.astype(float)

        loss = {}
        for k in ORDER:
            loss[k] = {}
            for a in FOUR:
                x = cost(k, a)
                loss[k][a] = np.nanmean(x)
                if metric == "brier" and k in ("detached", "heavy"):
                    extra[k + "_" + a] = branches[k][a][0]
        effects = {}
        for alt, plain in (("word", "base"), ("raw_word", "raw")):
            d = {}
            for k in ORDER:
                y, x = cost(k, plain), cost(k, alt)
                d[k] = y - x
                effects[alt + "_" + k] = summary(ex, x, y)
            low, initial, updated, high = [d[k] for k in ORDER]
            for label, x in (
                ("next", 0.5 * (initial - low + high - updated)),
                ("hour", 0.5 * (updated - low + high - initial)),
                ("interaction", high - updated - initial + low),
            ):
                # Loss deltas may be negative. Compute absolute differences only.
                baseline = np.where(np.isfinite(x), 0.0, np.nan)
                obj = paired(-x, baseline, ex.t)
                effects[alt + "_" + label] = dict(
                    n=obj["n"],
                    absolute=obj["absolute"],
                    p=obj["blocks"]["168"]["p"],
                    ci=obj["blocks"]["168"]["absolute"],
                    wins=obj["wins"],
                    monthly=[np.nanmean(x[ex.month == j]) for j in range(ex.nm)],
                )
        report[metric] = dict(loss=loss, effects=effects)
    return report, extra


def adjust(results, names):
    p = []
    for name in names:
        p.append(max(group[name]["p"] for group in results))
    return {
        k: dict(
            worst_p=a,
            holm=b,
            positive=bool(b < 0.05 and all(g[k]["ci"][0] > 0 for g in results)),
            negative=bool(b < 0.05 and all(g[k]["ci"][1] < 0 for g in results)),
        )
        for k, a, b in zip(names, p, holm(p))
    }


def main(only):
    TARGET.mkdir(parents=True, exist_ok=True)
    data = {}
    for g in GROUPS:
        ex = Experiment(g)
        p, extra = pool(ex)
        print(g, "equal mixture", flush=True)
        for k, v in p["pairs"].items():
            print(
                k,
                round(v["percent"], 4),
                np.round(v["blocks"]["168"]["percent"], 4),
                v["wins"],
                flush=True,
            )
        data[g] = dict(pool=p, n=ex.result["n"], assets=ex.result["assets"], months=ex.result["months"])
        if not only:
            a, t = contrasts(ex)
            data[g]["factor"] = a
            extra.update(t)
            print("factor absolute ×10000", flush=True)
            for k, v in a["brier"]["effects"].items():
                if "ci" in v:
                    print(
                        k,
                        round(10000 * v["absolute"], 3),
                        np.round(10000 * np.asarray(v["ci"]), 3),
                        flush=True,
                    )
        if not only:
            save(TARGET / (g + ".npz"), t=ex.t, assets=np.asarray(ex.result["assets"]), **extra)
        write(TARGET / (g + ".json"), data[g])

    def compact(g):
        return {
            k: v["blocks"]["168"] | {"ci": v["blocks"]["168"]["percent"]}
            for k, v in data[g]["pool"]["pairs"].items()
        }

    output = {"mixture": adjust([compact(g) for g in GROUPS[1:]], CHALLENGERS[:5])}
    if not only:
        names = [alt + "_" + e for alt in ("word", "raw_word") for e in ("next", "hour", "interaction")]
        output["factor"] = adjust([data[g]["factor"]["brier"]["effects"] for g in GROUPS[1:]], names)
    write(TARGET / "joint.json", output)
    with (TARGET / "mixtures.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "group",
                "other",
                "ref_alone",
                "combined_brier",
                "aligned_pct",
                "disagreement_cost_pct",
                "gain_pct",
                "hindsight_weight",
                "hindsight_upper_pct",
            ]
        )
        for g in GROUPS:
            for k, v in data[g]["pool"]["parts"].items():
                writer.writerow(
                    [
                        g,
                        k,
                        v["single"],
                        v["paired_brier"],
                        v["target"],
                        v["disagreement"],
                        v["gain"],
                        v["hindsight_alpha"],
                        v["hindsight_best"],
                    ]
                )
    print(output, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only-pooling", action="store_true")
    main(p.parse_args().only_pooling)
