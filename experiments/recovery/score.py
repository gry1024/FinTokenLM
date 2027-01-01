"""Score the distribution of the last observed high-risk checkpoint.

Every model sees exactly the same alarm origins, selected on pre-origin data.
Weight is attached to alarm origins, not to the number of simulated paths.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from cohort.panel import periods, store, date
from study.stats import holm, paired, write
from recovery import horizon as hz

HOME = Path(__file__).resolve().parent
OUT = HOME / "results"
PRIMARY = (
    ("v1_word", "v1_base"),
    ("gru_word", "gru_base"),
    ("gru_raw_word", "gru_raw"),
    ("gru_word", "gru_raw"),
)
ADDITIONAL = (
    ("v1_word", "table"),
    ("v1_base", "table"),
    ("table", "prior"),
    ("table", "all"),
    ("gru_word", "table"),
    ("gru_raw", "table"),
    ("gru_base", "table"),
    ("gru_raw", "gru_candle"),
    ("gru_word", "gru_shape"),
    ("gru_word", "gru_soft"),
    ("gru_word", "gru_candle"),
    ("v1_word", "gru_word"),
    ("v1_base", "gru_base"),
    ("v1_word", "gru_raw"),
    ("v1_word.guided", "v1_word"),
    ("v1_base.guided", "v1_base"),
    ("v1_word.guided", "v1_base.guided"),
    ("gru_word.guided", "gru_word"),
    ("gru_raw.guided", "gru_raw"),
    ("table", "six_hour"),
    ("table", "silence"),
    ("table", "repeat"),
)
ORIGINAL = ("v1_word", "v1_base")
SHARED = ("gru_word", "gru_base", "gru_raw", "gru_raw_word", "gru_candle", "gru_shape", "gru_soft")
REPLICA = ("cohort", "early")


def load(group, v1_only=False):
    blocks = {}
    models = ORIGINAL if v1_only else ORIGINAL + SHARED
    months = periods(group)
    for i, m in enumerate(months):
        folder = store(group) / m / "recovery"
        with np.load(folder / "observations.npz") as f:
            if i == 0:
                assets = f["assets"]
            if not np.array_equal(assets, f["assets"]):
                raise ValueError("roster changed")
            n = len(f["t"])
            if not n:
                continue
            for k in ("t", "asset", "lower", "d", "y", *hz.CANDIDATES):
                blocks.setdefault(k, []).append(f[k])
            blocks.setdefault("month", []).append(np.full(n, i))
        for model in models:
            with np.load(folder / (model + ".npz")) as z:
                for tag, key in (
                    ("", "curve"),
                    (".guided", "guided"),
                    (".tail", "tail"),
                    (".crps", "crps"),
                    (".p90", "p90"),
                    (".max", "maximum"),
                ):
                    blocks.setdefault(model + tag, []).append(z[key])
    values = {k: np.concatenate(v) for k, v in blocks.items()}
    return assets, months, values


def summary(v):
    d, low, y = v["d"], v["lower"], v["y"]
    labels = hz.survival(d)
    features, rows = {}, {}
    for method, curve in v.items():
        if curve.ndim != 2:
            continue
        if curve.shape != labels.shape or np.any(np.diff(curve, axis=1) > 1e-7):
            raise ValueError("invalid checkpoint distribution")
        metrics = hz.scores(curve, d, low)
        metrics["mae50"] = metrics["excess50"] + metrics["short50"]
        if method + ".crps" in v:
            metrics["crps"] = v[method + ".crps"]
            metrics["tail"] = v[method + ".tail"]
            metrics["above90"] = (y > v[method + ".p90"]).astype(float)
            metrics["unreached"] = (y > v[method + ".max"]).astype(float)
        features[method] = metrics
        result = {k: float(np.mean(a)) for k, a in metrics.items() if k not in ("free_loss", "free_n")}
        result["free_rps"] = float(metrics["free_loss"].sum() / metrics["free_n"].sum())
        result["curve"] = curve.mean(axis=0)
        result["step_loss"] = ((curve - labels) ** 2).mean(axis=0)
        rows[method] = result
    return features, rows


def relative(a, b):
    den = np.sum(b, dtype=float)
    return 100 * (1 - np.sum(a, dtype=float) / den) if den > 0 else None


def contrasts(assets, months, v, features):
    # Keep missing markets, hours without an alert and month-end omissions at zero weight.
    t = np.arange(date(months[0]), date(months[-1], 1), 3600, dtype="i8")
    rows, cols = np.searchsorted(t, v["t"]), v["asset"]
    if not np.array_equal(t[rows], v["t"]) or len(np.unique(rows * len(assets) + cols)) != len(rows):
        raise ValueError("unaligned or duplicated alarms")

    def dense(a):
        data = np.full((len(t), len(assets)), np.nan)
        data[rows, cols] = a
        return data

    comp = {}
    for newer, old in PRIMARY + ADDITIONAL:
        if not all(k in features for k in (newer, old)):
            continue
        targets = ["rps", "cost80"]
        if (newer, old) in PRIMARY:
            targets += ["crps", "tail", "end_brier", "mae50", "cost50", "cost90"]
        elif (newer, old) in (
            ("gru_word", "gru_candle"),
            ("gru_word", "gru_shape"),
            ("gru_word", "gru_soft"),
        ):
            targets += ["crps", "tail", "end_brier"]
        for k in targets:
            a = features[newer][k]
            b = features[old][k]
            item = paired(
                dense(a), dense(b), t, blocks=(24, 72, 168) if (newer, old) in PRIMARY else (168,)
            )
            item["monthly"] = [
                relative(a[v["month"] == j], b[v["month"] == j]) for j in range(len(months))
            ]
            item["by_asset"] = [relative(a[cols == j], b[cols == j]) for j in range(len(assets))]
            comp[f"{k}:{newer}/{old}"] = item
    return comp


def archive(group, assets, v, rows):
    # Frequencies are integer path counts divided by 384. Keep counts to reconstruct any
    # desired quantile exactly, without distributing 384 x 13 draws for each alarm.
    raw = dict(
        t=v["t"].astype("u4"),
        asset=v["asset"].astype("u1"),
        assets=assets,
        lower=v["lower"].astype("u1"),
        d=v["d"].astype("u1"),
        y=v["y"],
    )
    for name in rows:
        if name.endswith(".guided"):
            continue
        if name in hz.CANDIDATES:
            raw[name] = v[name]
            continue
        counts = np.rint(384 * v[name]).astype("u2")
        if np.max(np.abs(counts / 384.0 - v[name])) > 1e-10:
            raise ValueError("non-empirical base curve")
        raw[name] = counts
        raw[name + ".crps"] = v[name + ".crps"]
        raw[name + ".tail"] = v[name + ".tail"]
    np.savez_compressed(OUT / (group + ".npz"), **raw)


def score(group, v1_only):
    assets, months, data = load(group, v1_only)
    features, rows = summary(data)
    comparisons = contrasts(assets, months, data, features)
    d, lower = data["d"], data["lower"]
    report = dict(
        group=group,
        assets=assets,
        months=months,
        n=len(d),
        hours=len(np.unique(data["t"])),
        n_alarms_by_asset=np.bincount(data["asset"], minlength=len(assets)),
        actual=np.bincount(d, minlength=13),
        lower=np.bincount(lower, minlength=13),
        known_minutes=float(5 * lower.mean()),
        minutes=float(5 * d.mean()),
        end=int((d == 12).sum()),
        actual_curve=hz.survival(d).mean(axis=0),
        methods=rows,
        pairs=comparisons,
    )
    root = OUT / "initial" if v1_only else OUT
    write(root / f"{group}.json", report)
    if not v1_only:
        archive(group, assets, data, rows)
    print(
        group,
        "alarms",
        len(d),
        "known",
        round(report["known_minutes"], 2),
        "last",
        round(report["minutes"], 2),
        "past boundary",
        round(100 * report["end"] / len(d), 2),
    )
    for key, item in comparisons.items():
        if key.startswith("rps:") or key in ["crps:v1_word/v1_base", "crps:gru_word/gru_base"]:
            print(
                key,
                round(item["percent"], 3),
                np.round(item["blocks"]["168"]["percent"], 3),
                f"{item['wins']}/{item['assets']}",
            )
    return report


def adjust(rows, groups, outfile):
    family = {}
    for a, b in PRIMARY:
        key = "rps:" + a + "/" + b
        pairs = {g: rows[g]["pairs"][key] for g in groups}
        family[key] = dict(
            p=max(r["blocks"]["168"]["p"] for r in pairs.values()),
            groups={
                g: dict(gain=x["percent"], ci=x["blocks"]["168"]["percent"], p=x["blocks"]["168"]["p"])
                for g, x in pairs.items()
            },
        )
    for r, adjusted in zip(family.values(), holm([r["p"] for r in family.values()])):
        r["holm"] = float(adjusted)
        r["supported"] = bool(r["holm"] < 0.05 and min(x["ci"][0] for x in r["groups"].values()) > 0)
    write(OUT / outfile, family)


def collect(groups, v1_only):
    reports = {g: score(g, v1_only) for g in groups}
    if v1_only:
        return
    if all(g in groups for g in REPLICA):
        adjust(reports, REPLICA, "replication.json")
    if "transfer" in groups:
        adjust(reports, ("transfer",), "transfer_primary.json")
    available = [g for g in ("client", *REPLICA, "transfer") if (OUT / f"{g}.json").exists()]
    with (OUT / "means.csv").open("w", newline="") as f:
        fields = [k for k in reports[groups[0]]["methods"]["v1_word"] if k not in ("curve", "step_loss")]
        w = csv.DictWriter(f, fieldnames=["group", "model", "alarms", *fields])
        w.writeheader()
        for g in available:
            doc = json.loads((OUT / f"{g}.json").read_text())
            for name, row in doc["methods"].items():
                w.writerow(dict(group=g, model=name, alarms=doc["n"], **{k: row.get(k) for k in fields}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="*", default=["client", *REPLICA])
    parser.add_argument("--v1-only", action="store_true")
    options = parser.parse_args()
    collect(options.groups, options.v1_only)
