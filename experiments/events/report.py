"""Paired contrasts retain the month that contains both members and all other markets."""

from __future__ import annotations
import itertools
import json
from pathlib import Path
import argparse

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ["client", "cohort", "early"]
AREAS = [("W", "B"), ("VW", "V"), ("VNW", "VN"), ("VNAW", "VNA"), ("VNAMW", "VNAM")]
PRIMARY = ["W-B", "VNAMW-VNAM"]
RIVALS = ["shape", "vol", "count", "equal", "target", "Z", "X", "carry"]
BOOTSTRAP_REPS = 10000


def intervals(samples):
    return np.quantile(samples, [0.025, 0.975], axis=0)


def holm(p):
    order = np.argsort(p)
    corrected = np.empty(len(p))
    corrected[order] = np.maximum.accumulate(
        np.asarray(p)[order] * np.arange(len(p), 0, -1)
    ).clip(0, 1)
    return corrected


def weights(m):
    rng = np.random.default_rng(2047)
    starts = rng.integers(0, m, size=(BOOTSTRAP_REPS, m // 2))
    blocks = np.concatenate([starts, (starts + 1) % m], axis=1)
    return np.eye(m)[blocks].sum(1)


def basic(x):
    return [float(x.min()), float(x.max())]


def report(group):
    with np.load(ROOT / f"{group}.npz") as z:
        data = dict(z)
    arms = data["names"].tolist()
    months, month = np.unique(data["m"], return_inverse=True)
    assets, asset = np.unique(data["s"], return_inverse=True)
    time = np.eye(len(months))[month].T
    cross = np.eye(len(assets))[asset].T
    signs = np.asarray(list(itertools.product([-1, 1], repeat=len(months))))
    wt = weights(len(months))

    def boot(numerator, denominator):
        return (wt @ (time @ numerator)) / (wt @ (time @ denominator))

    n = data["n"]
    paired = data["matched"]
    strict = data["strict"]
    eligible = data["eligible"]
    count = int(n.sum())
    npairs = int(paired.sum())
    nstrict = int(strict.sum())
    nk = int(eligible.sum())
    metrics = [
        "absolute",
        "paired",
        "J",
        "J_strict",
        "cost",
        "A",
        "M",
        "direction",
        "predicted",
        "changed",
    ]

    def denominator(key):
        return n if key == "absolute" else strict if key == "J_strict" else paired

    scores = {}
    for j, name in enumerate(arms):
        item = {}
        for key in metrics:
            nums = data[key][:, j]
            den = denominator(key)
            item[key] = nums.sum() / den.sum()
        item["J95"] = intervals(boot(data["J"][:, j], paired)).tolist()
        item["direction95"] = intervals(boot(data["direction"][:, j], paired)).tolist()
        if item["changed"] > 0:
            item["directionNoTies"] = item["direction"] / item["changed"]
            item["predictionNoTies"] = item["predicted"] / item["changed"]
        scores[name] = item
    contrasts = {}
    for left, right in AREAS + [("W", r) for r in RIVALS]:
        key = left + "-" + right
        i = arms.index(left)
        j = arms.index(right)
        item = {}
        for metric in ["J", "J_strict", "absolute", "paired"]:
            diff = data[metric][:, i] - data[metric][:, j]
            if metric in ["absolute", "paired"]:
                diff = -diff
            den = denominator(metric)
            item[metric] = diff.sum() / den.sum()
            bs = boot(diff, den)
            item[metric + "95"] = intervals(bs).tolist()
            if metric == "J" and key in PRIMARY:
                dm = time @ diff
                am = cross @ diff
                nm = time @ den
                na = cross @ den
                supported = na > 0
                item.update(
                    J9875=np.quantile(bs, [0.00625, 0.99375]).tolist(),
                    pSign=float(np.mean(signs @ dm >= dm.sum() - 1e-12)),
                    monthsPositive=int((dm > 0.0).sum()),
                    marketsPositive=int((am > 0.0).sum()),
                    markets=int(supported.sum()),
                    equalMarket=float((am[supported] / na[supported]).mean()),
                    withoutMonth=basic((dm.sum() - dm) / (nm.sum() - nm)),
                    withoutMarket=basic((am.sum() - am) / (na.sum() - na)),
                    monthly=(dm / nm).tolist(),
                    byMarket={s: float(v / g) for s, v, g in zip(assets, am, na) if g > 0},
                )
        # On the matched subset, pair-average fit + within-pair discrimination
        # add up exactly to the total Brier improvement.
        center = data["paired"][:, j] - data["paired"][:, i] - data["J"][:, i] + data["J"][:, j]
        item["center"] = center.sum() / paired.sum()
        item["center95"] = intervals(boot(center, paired)).tolist()
        contrasts[key] = item
    adjusted = {}
    first = np.unique(data["m"], return_index=True)[1]
    for j, key in enumerate(data["small"].tolist()):
        item = dict(lam=data["lam"][first, j].tolist(), pairs=data["scale_n"][first].tolist())
        for metric, den in [("J", paired), ("absolute", n)]:
            current = data["adjusted_" + metric][:, j]
            item[metric] = current.sum() / den.sum()
            for comp in [key, "B"]:
                diff = current - data[metric][:, arms.index(comp)]
                if metric == "absolute":
                    diff = -diff
                label = metric + "_over_" + comp
                item[label] = diff.sum() / den.sum()
                item[label + "95"] = intervals(boot(diff, den)).tolist()
        adjusted[key] = item
    weights_by_asset = {s: int(k) for s, k in zip(assets, cross @ paired)}
    all_selected = dict(
        n=nk,
        actual=data["selected_direction"].sum() / nk,
        predicted=data["selected_predicted"].sum() / nk,
        J=data["selected_J"].sum() / nk,
        actual95=intervals(boot(data["selected_direction"], eligible)).tolist(),
        J95=intervals(boot(data["selected_J"], eligible)).tolist(),
        higher=int(data["selected_positive"].sum()),
        equal=int(data["selected_equal"].sum()),
    )
    return dict(
        plan=str(data["plan"]),
        supplement=str(data["extra"]),
        adjusted=adjusted,
        months=months.tolist(),
        assets=assets.tolist(),
        n=count,
        matched=npairs,
        strict=nstrict,
        allY=data["event"].sum() / count,
        matchedY=data["paired_event"].sum() / npairs,
        meanDifferences=(data["metric_sum"].sum(0) / npairs).tolist(),
        stages=data["tally"].sum(0).tolist(),
        countsByAsset=weights_by_asset,
        countsByMonth=(time @ paired).astype(int).tolist(),
        arms=scores,
        contrasts=contrasts,
        selected=all_selected,
    )


def compact(x):
    if isinstance(x, dict):
        return {key: compact(value) for key, value in x.items()}
    if isinstance(x, list):
        return [compact(v) for v in x]
    if isinstance(x, float):
        return round(float(x), 10)
    return x


def summarize(data):
    for group, x in data.items():
        print(
            group,
            "observations",
            x["n"],
            "pairs",
            x["matched"],
            "strict",
            x["strict"],
            "event",
            x["allY"],
            "matched event",
            x["matchedY"],
        )
        print("Matching deviations", np.round(x["meanDifferences"], 3))
        print("Counts", x["countsByAsset"])
        print(
            "                 Brier  paired        J     strict      Act    Price    Cost   Actual Predicted  Non-tie"
        )
        for name, d in x["arms"].items():
            print(
                "%-10s  %.6f %.6f %8.3f %8.3f %8.3f %8.3f %8.3f %8.3f %8.3f %8.3f"
                % (
                    name,
                    d["absolute"],
                    d["paired"],
                    *(d[k] * 1e4 for k in ["J", "J_strict", "A", "M", "cost"]),
                    d["direction"] * 100,
                    d["predicted"] * 100,
                    d["changed"] * 100,
                )
            )
        print("W gap >=3pp", x["selected"])
        for name, v in x["adjusted"].items():
            print(
                "adjusted",
                name,
                "J*1e4",
                round(v["J"] * 1e4, 3),
                "Brier",
                round(v["absolute"], 6),
                "lambda",
                np.round(v["lam"], 2),
            )
        print("W adjusted", x["adjusted"]["W"])
        print(
            "Contrast      J                  J95           Full Brier improvement             CI"
        )
        for name, d in x["contrasts"].items():
            print(
                "%-12s%9.3f [%8.3f, %8.3f]  %13.3f         [%8.3f, %8.3f]"
                % (
                    name,
                    d["J"] * 1e4,
                    *(np.array(d["J95"]) * 1e4),
                    d["absolute"] * 1e4,
                    *(np.array(d["absolute95"]) * 1e4),
                )
            )
            if name in PRIMARY:
                print(
                    " pSign",
                    d["pSign"],
                    "pHolm",
                    d.get("pHolm"),
                    "months",
                    d["monthsPositive"],
                    "markets",
                    d["marketsPositive"],
                    "equal",
                    d["equalMarket"] * 1e4,
                    "withoutMarket",
                    np.array(d["withoutMarket"]) * 1e4,
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--development", action="store_true")
    args = ap.parse_args()
    groups = GROUPS[:1] if args.development else GROUPS
    data = {g: report(g) for g in groups}
    if not args.development:
        primary = [data[g]["contrasts"][key] for key in PRIMARY for g in GROUPS[1:]]
        for item, val in zip(primary, holm([item["pSign"] for item in primary])):
            item["pHolm"] = val
        (ROOT / "findings.json").write_text(
            json.dumps(compact(data), separators=(",", ":")) + "\n"
        )
        examples = {g: json.loads((ROOT / f"{g}_cases.json").read_text()) for g in groups}
        (ROOT / "examples.json").write_text(json.dumps(examples, separators=(",", ":")) + "\n")
    summarize(data)
