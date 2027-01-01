"""Rescore every saved duration distribution using only NumPy and the standard library."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from proof.read import Calendar, holm

HERE = Path(__file__).resolve().parent
PRIMARY = (
    ("v1_word", "v1_base"),
    ("gru_word", "gru_base"),
    ("gru_raw_word", "gru_raw"),
    ("gru_word", "gru_raw"),
)
GROUPS = ("client", "cohort", "early", "transfer")


def observations(group):
    with np.load(HERE / "results" / f"{group}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def score(z, ratio=4.0):
    """Last active checkpoint >= j. All twelve outcomes count, including a known prefix."""
    d = z["d"].astype(int)
    points = np.arange(1, 13)
    actual = d[:, None] >= points
    free = points > z["lower"][:, None]
    methods = {}
    for k, a in z.items():
        if a.ndim != 2:
            continue
        p = a.astype(float) / 384.0 if np.issubdtype(a.dtype, np.integer) else a
        loss = (p - actual) ** 2
        stay = (p > 1 / (ratio + 1) + 1e-10).sum(axis=1)
        short = 5 * np.maximum(d - stay, 0)
        excess = 5 * np.maximum(stay - d, 0)
        methods[k] = dict(
            curve=p,
            rps=loss.mean(axis=1),
            free=loss[free].mean(),
            stay=5 * stay,
            short=short,
            excess=excess,
            cost=excess + short * ratio,
        )
    return methods


def paired(z, newer, older, block=168):
    # The alarm panel can have long gaps. Add two zero-weight sentinels to
    # use the first and last hours of the complete calendar in the resample.
    dates = z["t"].astype("datetime64[s]").astype("datetime64[M]")
    first, end = dates.min(), dates.max() + np.timedelta64(1, "M")
    limits = np.array([first, end]).astype("datetime64[s]").astype("i8")
    t = np.r_[z["t"], limits[0], limits[1] - 3600]
    rows = dict(t=t, asset=np.r_[z["asset"], 0, 0], previous=np.zeros(len(t)))
    # Discard a sentinel if that market-hour is already an alarm.
    ok = ~np.isin(t[-2:], t[:-2])
    take = np.r_[np.ones(len(t) - 2, dtype=bool), ok]
    rows = {k: a[take] for k, a in rows.items()}
    ref = Calendar(dict(hours=len(np.unique(rows["t"])), assets=z["assets"]), rows, block)
    pack = lambda a: np.r_[a, 0.0, 0.0][take]
    return ref.paired(pack(newer), pack(older), pack(np.ones(len(newer))).astype(bool))


def dump(path, z, methods, name, asset):
    sel = np.flatnonzero(z["assets"][z["asset"]] == asset) if asset else np.arange(len(z["d"]))
    m = methods[name]
    with Path(path).open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "asset",
                "origin_utc",
                "lower",
                "d",
                "realized_ratio",
                *[f"P(D>={j})" for j in range(1, 13)],
                "rps",
                "scheduled_min",
                "short_min",
                "excess_min",
                "cost",
            ]
        )
        for i in sel:
            w.writerow(
                [
                    z["assets"][z["asset"][i]],
                    str(np.datetime64(int(z["t"][i]), "s")) + "Z",
                    z["lower"][i],
                    z["d"][i],
                    z["y"][i],
                    *m["curve"][i],
                    *(m[k][i] for k in ("rps", "stay", "short", "excess", "cost")),
                ]
            )
    print(f"{len(sel):,} rows -> {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", choices=(*GROUPS, "prior"))
    parser.add_argument("--ratio", type=float, default=4, help="cost of leaving early / extra minute")
    parser.add_argument("--csv")
    parser.add_argument("--model", default="gru_word")
    parser.add_argument("--asset", help="only affects exported rows")
    args = parser.parse_args()
    if args.csv and not args.group:
        parser.error("choose one group for export")
    if not np.isfinite(args.ratio) or args.ratio < 0:
        parser.error("choose a non-negative cost ratio")
    p = {}
    for group in [args.group] if args.group else GROUPS:
        z = observations(group)
        methods = score(z, args.ratio)
        if args.csv:
            dump(args.csv, z, methods, args.model, args.asset)
        print(f"\n{group}   {len(z['d']):,} alarms   short/excess={args.ratio:g}")
        print("model                 RPS   free RPS   plan(min)    short    extra    cost")
        for name, m in methods.items():
            print(
                f"{name:16} {m['rps'].mean():9.6f} {m['free']:10.6f} ",
                *(f"{m[k].mean():8.3f}" for k in ("stay", "short", "excess", "cost")),
            )
        p[group] = []
        for a, b in PRIMARY:
            row = paired(z, methods[a]["rps"], methods[b]["rps"])
            ci = row["blocks"]["168"]
            p[group].append(ci["p"])
            bounds = ", ".join(f"{x:+.3f}" for x in ci["percent"])
            print(f"{a}/{b}   {row['percent']:+.3f}%  [{bounds}]   p={ci['p']:.6f}")
    if "cohort" in p and "early" in p:
        print("cohort AND early, Holm", np.round(holm(np.maximum(p["cohort"], p["early"])), 6))
    if "transfer" in p:
        print("transfer, Holm", np.round(holm(p["transfer"]), 6))


if __name__ == "__main__":
    main()
