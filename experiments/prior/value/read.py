"""Cost-loss diagrams and an exact Brier decomposition. No tuning or model refit."""

from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from proof.read import Calendar, load

GROUPS = ("transfer", "prior")
PAIRS = {"main": ("M", "X"), "word": ("M", "noW"), "ratio": ("M", "ratio"), "tape": ("T", "T0")}
BANDS = (0, 0.1, 0.2, 0.5, 0.8, 1.0)


def models(meta, z, also_cal):
    x, t, b, r = [z["p__" + k].astype("d") for k in ("raw", "word", "base", "ratio")]
    pack = dict(
        X=x, M=0.75 * x + 0.25 * t, noW=0.75 * x + 0.25 * b, ratio=0.75 * x + 0.25 * r, T=t, T0=b
    )
    yield "raw", pack
    if not also_cal:
        return
    from calibration.online import replay

    stamps, idx = np.unique(z["t"].astype("i8"), return_inverse=True)
    cell = (idx, z["asset"])
    y = np.full((len(stamps), len(meta["assets"])), np.nan)
    y[cell] = z["y"] > 1
    out = {}
    for k, p in pack.items():
        reported = np.full_like(y, np.nan)
        reported[cell] = p
        _, local, _ = replay(stamps, reported, y)
        out[k] = local[cell]
    yield "online", out


def diagram(group, also_cal):
    meta, z = load(group)
    n = len(z["t"])
    clock = Calendar(meta, z, 168)
    y = (z["y"] > 1).astype(float)
    n_hours = len(clock.hours)
    counts = clock.resample(np.bincount(clock.row, minlength=n_hours))
    sup = np.zeros_like(counts)

    def sample(x):
        mu = x.mean()
        draws = clock.resample(np.bincount(clock.row, weights=x, minlength=n_hours)) / counts
        return mu, draws

    panels = {}
    for stage, d in models(meta, z, also_cal):
        panels[stage] = {}
        for pair, (left, right) in PAIRS.items():
            p, q = d[left], d[right]
            brier = (y - q) ** 2 - (y - p) ** 2
            bands = []
            for l, h in zip(BANDS[:-1], BANDS[1:]):
                # Twice the exact integral of the incremental utility, NOT a grid sum.
                a = p.clip(l, h)
                b = q.clip(l, h)
                x = (a - b) * (2 * y - a - b)
                mu, reps = sample(x)
                bands.append(dict(low=l, high=h, area=mu, ci=np.quantile(reps, [0.025, 0.975]).tolist()))
            assert abs(sum(it["area"] for it in bands) - brier.mean()) < 1e-12
            rows = []
            for j in range(1, 100):
                c = j / 100
                move = (p >= c).astype(np.int8) - (q >= c).astype(np.int8)
                effect = move * (y - c) * 1000
                g, boot = sample(effect)
                sup = np.maximum(sup, abs(boot - g))
                rows.append(
                    dict(
                        price=j,
                        extra=int(move.sum()),
                        hits=int((move * y).sum()),
                        changes=int(np.count_nonzero(move)),
                        net=g,
                        ci=np.quantile(boot, [0.025, 0.975]).tolist(),
                    )
                )
            print(
                group,
                stage,
                pair,
                "Brier per 100k",
                round(1e5 * brier.mean(), 3),
                "parts",
                np.round([1e5 * x["area"] for x in bands], 3),
                "c=.2",
                round(rows[19]["net"], 3),
                flush=True,
            )
            panels[stage][pair] = dict(brier=brier.mean(), parts=bands, lines=rows)
    width = float(np.quantile(sup, 0.975))
    print(group, "simultaneous radius", width)
    for stage, comp in panels.items():
        for key, row in comp.items():
            pos = [r["price"] for r in row["lines"] if r["net"] > width]
            neg = [r["price"] for r in row["lines"] if r["net"] < -width]
            print(stage, key, "wholly above", pos, "wholly below", neg, flush=True)
    return dict(n=n, events=int(y.sum()), halfwidth=width, panels=panels)


def deliver(groups):
    (HERE / "curves.json").write_text(
        json.dumps(groups, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    )
    with (HERE / "curves.csv").open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "group",
                "stage",
                "test",
                "price_pct",
                "changed",
                "checks_added",
                "hits_added",
                "net_per_1000",
                "point_lo",
                "point_hi",
                "simultaneous_lo",
                "simultaneous_hi",
            ]
        )
        for group, d in groups.items():
            h = d["halfwidth"]
            for stage, comp in d["panels"].items():
                for pair, row in comp.items():
                    for v in row["lines"]:
                        w.writerow(
                            [
                                group,
                                stage,
                                pair,
                                v["price"],
                                v["changes"],
                                v["extra"],
                                v["hits"],
                                v["net"],
                                *v["ci"],
                                v["net"] - h,
                                v["net"] + h,
                            ]
                        )
    from studio.archive import emit

    print(emit("curves", groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw", action="store_true", help="NumPy only. Computes a narrower family than the report."
    )
    parser.add_argument("--save", action="store_true")
    a = parser.parse_args()
    if a.raw and a.save:
        parser.error("save requires both raw and calibrated forecasts")
    results = {g: diagram(g, not a.raw) for g in GROUPS}
    if a.save:
        deliver(results)
