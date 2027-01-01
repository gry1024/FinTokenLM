"""Recompute paired effects from records without touching the upstream prices or training code."""

from __future__ import annotations

import csv
import json
import sys

import numpy as np
from scipy.special import expit, logit

from run import RESULTS, write, GROUPS
from receive import PRIMARY, PRIMARY_NAMES, unpack
from study.stats import align, starts, sums, holm

B = 6000
FOCUS = (
    *PRIMARY,
    ("B5", "W"),
    ("B5", "D1"),
    ("B5", "B"),
    ("B5", "Xpeer5"),
    ("B5", "B5_stale"),
    ("B5", "B5_silence"),
    ("B5", "B5_public"),
    ("W", "W_stale"),
    ("W", "W_silence"),
    *((f"flat_{k}", k) for k in ("W", "B5", "D5", "K5", "BW5")),
)
DISPLAY = (
    "X",
    "W",
    "W_freq",
    "W_diff",
    "W_history",
    "W_stale",
    "B5",
    "D5",
    "K5",
    "BW5",
    "D1",
    "B",
    "B5_stale",
    "B5_silence",
    "B5_public",
    "Xpeer",
    "RV",
    "Mkt",
    "Z",
    "All",
)


def verify(a):
    f = a["fold"]
    if set(a["senders"]) & set(a["assets"]):
        raise ValueError("receiver overlap")
    for k in PRIMARY_NAMES:
        if not np.array_equal(a["valid"], np.isfinite(a[k])):
            raise ValueError("coverage")
        y = np.nansum(np.square(a[k] - a["y"]), axis=1)
        if not np.allclose(
            y, a["hourly_loss"][:, a["models"].tolist().index(k)], rtol=0, atol=1e-12
        ):
            raise ValueError("loss")
    for k, tag, lookup in [("W", "w", "w_lookup"), ("B5", "b", "b_centers")]:
        ids = unpack(a[tag + "_frame"])
        broadcast = a[lookup][f[:, None], ids].mean(1)
        if not np.allclose(broadcast, a[tag + "_contribution"], atol=1e-13, rtol=0):
            raise ValueError("decode")
        d = a["rate"][f, None] * (broadcast[:, None] - a[tag + "_discount"])
        q = expit(logit(a["X"].clip(1e-6, 1 - 1e-6)) + d.clip(-1.25, 1.25))
        if not np.allclose(q, a[k], rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError("forecast from frames")


def bootstrap(t, fold, series, block):
    if block == "month":
        n = int(fold.max()) + 1
        ix = np.random.default_rng(21717).integers(0, n, (B, n))
        return {k: np.bincount(fold, weights=a, minlength=n)[ix].sum(1) for k, a in series.items()}
    ix, length = align(t)
    draws = starts(length, block, B, 22017 + block)
    x = np.zeros(length)

    def resample(v):
        x[ix] = v
        return sums(x, draws, block)

    return {k: resample(a) for k, a in series.items()}


def assess(current, draw, model, ref):
    d = (current[ref] - current[model]) / current["n"]
    g = 100 * (1 - current[model] / current[ref])
    delta = (draw[ref] - draw[model]) / draw["n"]
    lo, hi = np.quantile(100 * (1 - draw[model] / draw[ref]), [0.025, 0.975])
    p = (1 + (np.abs(delta - d) >= abs(d)).sum()) / (B + 1)
    return dict(gain=g, low=lo, high=hi, delta=d, p=p)


def paired(group, a):
    names = a["models"].tolist()
    series = dict(zip(names, a["hourly_loss"].T))
    series["n"] = a["valid"].sum(1)
    current = {k: x.sum() for k, x in series.items()}
    total = a["asset_loss"]
    common = a["valid"].all(0)
    n_asset = a["valid"].sum(0)
    rows = []
    for block in (168, 24, 72, 336, "month"):
        pairs = PRIMARY
        data = {k: series[k] for k in ("n", *PRIMARY_NAMES)}
        if block == 168:
            pairs = tuple(dict.fromkeys((*FOCUS, *[(k, "X") for k in names if k != "X"])))
            data = series
        draw = bootstrap(a["t"], a["fold"], data, block)
        for k, r in pairs:
            per = total[:, names.index(k), :]
            base = total[:, names.index(r), :]
            wins = base - per
            leave = 100 * (wins.sum() - wins.sum(0)) / (base.sum() - base.sum(0))
            drop = 100 * (wins.sum() - wins.sum(1)) / (base.sum() - base.sum(1))
            row = dict(
                group=group,
                model=k,
                ref=r,
                primary=int((k, r) in PRIMARY),
                block=block,
                **assess(current, draw, k, r),
                holm="",
                months=int((wins.sum(1) > 0).sum()),
                assets=int((wins.sum(0) > 0).sum()),
                leave_one_asset_low=leave.min(),
                leave_one_asset_high=leave.max(),
                leave_one_month_low=drop.min(),
                leave_one_month_high=drop.max(),
                full_assets=int(common.sum()),
                full_gain=100 * wins[:, common].sum() / base[:, common].sum()
                if common.any()
                else "",
                equal_assets=100 * np.mean(wins.sum(0) / base.sum(0)),
                equal_brier_gain=100
                * (wins.sum(0) / n_asset).sum()
                / (base.sum(0) / n_asset).sum(),
            )
            rows.append(row)
    return rows


def regimes(group, a):
    y = a["y"]
    n = a["valid"]
    down = a["decliners"]
    masks = {
        "all": np.ones(len(y), bool),
        "0-4": down <= 4,
        "5-11": (down > 4) & (down < 12),
        "12-16": down >= 12,
        "old_sign_12-16": a["decliners_fp"] >= 12,
        "sign_disagreement": a["decliners_fp"] != down,
    }
    rows = []
    for name, take in masks.items():
        events = y[take].sum()
        weight = n[take].sum()
        original = np.nansum((a["X"][take] - y[take]) ** 2)
        for k in PRIMARY_NAMES:
            p = a[k][take]
            actual = y[take]
            score = np.nansum((p - actual) ** 2)
            rows.append(
                dict(
                    group=group,
                    decliners=name,
                    model=k,
                    origins=take.sum(),
                    n=weight,
                    events=events,
                    observed=events / weight,
                    expected=np.nansum(p) / weight,
                    mae_count=np.abs(np.nansum(p, axis=1) - actual.sum(1)).mean(),
                    brier=score / weight,
                    gain=100 * (1 - score / original),
                    saved=original - score,
                )
            )
    return rows


def decisions(group, a):
    y = a["y"]
    n = a["valid"]
    series = {"n": n.sum(1), "hours": n.any(1).astype(float)}
    for k in PRIMARY_NAMES:
        p = a[k]
        e = np.nansum(p, axis=1) - y.sum(1)
        series[k + "_mae"] = np.abs(e)
        series[k + "_mse"] = np.square(e)
        for cut in (10, 20):
            alert = p >= cut / 100
            loss = (alert & ~y) + (100 / cut - 1) * (~alert & y)
            series[k + f"_cost{cut}"] = loss.sum(1)
    current = {k: x.sum() for k, x in series.items()}
    draw = bootstrap(a["t"], a["fold"], series, 168)
    result = []
    for k in PRIMARY_NAMES:
        if k == "X":
            continue
        for metric in ("mae", "mse", "cost10", "cost20"):
            s, r = k + "_" + metric, "X_" + metric
            denom = current["n"] if metric.startswith("cost") else len(y)
            if not metric.startswith("cost"):
                cur = {**current, "n": denom}
                sim = {**draw, "n": draw["hours"]}
            else:
                cur, sim = current, draw
            result.append(
                dict(
                    group=group,
                    model=k,
                    metric=metric,
                    value=current[s] / denom,
                    reference=current[r] / denom,
                    **assess(cur, sim, s, r),
                )
            )
    return result


def example(group, a, j=0, i=None):
    if i is None:
        i = np.flatnonzero(a["valid"][j])[0]
    f = int(a["fold"][j])
    sample = {
        "group": group,
        "utc": str(np.datetime64(int(a["t"][j]), "s")),
        "senders": a["senders"].tolist(),
        "asset": str(a["assets"][i]),
        "X": a["X"][j, i],
        "D5": a["D5"][j, i],
        "decliners": int(a["decliners"][j]),
        "rate": a["rate"][f],
        "event": bool(a["y"][j, i]),
        "events": int(a["y"][j].sum()),
        "expected_X": np.nansum(a["X"][j]),
        "active": int(a["valid"][j].sum()),
    }
    for name, key, table in [("B5", "b", "b_centers"), ("W", "w", "w_lookup")]:
        frame = a[key + "_frame"][[j]]
        sample[name] = {
            "hex": frame.tobytes().hex(),
            "ids": unpack(frame)[0].tolist(),
            "lookup": a[table][f].tolist(),
            "broadcast": a[key + "_contribution"][j],
            "local": a[key + "_discount"][j, i],
            "p": a[name][j, i],
            "expected": np.nansum(a[name][j]),
        }
    return sample


def json_write(file, doc):
    def plain(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))

    file.write_text(
        json.dumps(doc, default=plain, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )


def main(groups):
    pairs = []
    regimes_all = []
    auxiliary = []
    web = {}
    frames = []
    examples = []
    levels = []
    for group in groups:
        folder = RESULTS / group
        with np.load(folder / "hourly.npz") as z:
            a = dict(z)
        verify(a)
        pairs.extend(paired(group, a))
        regimes_all.extend(regimes(group, a))
        auxiliary.extend(decisions(group, a))
        frames.append(example(group, a))
        rises = (a["decliners"][:, None] >= 12) & (a["X"] < 0.2) & (a["B5"] >= 0.2)
        for status in (False, True):
            candidates = np.argwhere(rises & (a["y"] == status))
            if len(candidates):
                examples.append(example(group, a, *candidates[0]))
        for i, name in enumerate(a["assets"]):
            levels.append(
                dict(
                    group=group,
                    asset=name,
                    n=a["valid"][:, i].sum(),
                    events=a["y"][:, i].sum(),
                    **{k: np.nansum(a[k][:, i]) for k in PRIMARY_NAMES},
                    **{
                        k + "_brier": np.nanmean((a[k][:, i] - a["y"][:, i]) ** 2)
                        for k in PRIMARY_NAMES
                    },
                )
            )
        with (folder / "scores.csv").open() as f:
            web[group] = {
                row["model"]: {k: float(v) for k, v in row.items() if k != "model"}
                for row in csv.DictReader(f)
                if row["model"] in DISPLAY
            }
    main = [r for r in pairs if r["primary"] and r["block"] == 168]
    if {"cohort", "early"} <= set(groups):
        for block in (168, 24, 72, 336, "month"):
            family = [
                r
                for r in pairs
                if r["primary"] and r["block"] == block and r["group"] in ("cohort", "early")
            ]
            if len(family) != 10:
                raise ValueError("Holm family")
            for row, p in zip(family, holm([r["p"] for r in family])):
                row["holm"] = p
    write(RESULTS / "comparisons.csv", main)
    write(RESULTS / "sensitivity.csv", pairs)
    write(RESULTS / "breadth.csv", regimes_all)
    write(RESULTS / "operations.csv", auxiliary)
    write(RESULTS / "market_rates.csv", levels)
    json_write(
        RESULTS / "network.json",
        dict(groups=web, comparisons=main, frames=frames, examples=examples),
    )
    for r in main:
        print(
            r["group"],
            r["model"],
            r["ref"],
            *[round(r[k], 5) for k in ("gain", "low", "high", "p")],
            r["holm"],
            r["months"],
            r["assets"],
        )


if __name__ == "__main__":
    main(sys.argv[1:] or GROUPS)
