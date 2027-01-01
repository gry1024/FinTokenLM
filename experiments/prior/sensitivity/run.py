"""Re-evaluate the fixed quarter share with asset exclusions and equal-market weights."""
from __future__ import annotations

from pathlib import Path
import csv
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
from proof.read import Calendar, holm, load, test
from cost import alerts

GROUPS = ("prior", "transfer")
SCENARIOS = ("original", "omit_ETHDOWN", "complete", "equal")
PRIMARY = (("M", "X"), ("M", "M_T0"), ("M", "M_repeat"), ("M", "M_shape"))
OTHERS = (
    ("M", "M_ratio"), ("M", "M_vol"), ("M", "M_risk"), ("M", "M_candle"),
    ("T", "T0"), ("T", "X"), ("T", "candle"), ("T", "shape"),
    ("T", "ratio"), ("T", "vol"), ("T", "risk"),
)
ARMS = PRIMARY + OTHERS
PARTS = ("complete", "ETHDOWN", "other_short")


def utc(x):
    return str(np.datetime64(int(x), "s"))[:16] + "Z"


def assess(a, b):
    x, xs = a
    y, ys = b
    good = np.isfinite(xs) & np.isfinite(ys)
    d = y - x
    draws = ys[good] - xs[good]
    bounds, p = test(draws, d)
    ratio = np.quantile(100 * draws / ys[good], [.025, .975])
    return dict(
        brier=x, ref=y, d=d, d_ci=bounds, pct=100 * d / y, ci=ratio, p=p, draws=int(good.sum()),
    )


def panel(group):
    meta, z = load(group)
    cal = Calendar(meta, z, 168)
    asset, time = z["asset"], z["t"]
    names = np.array(meta["assets"])
    n = np.bincount(asset, minlength=len(names))
    active = n > 0
    complete = n == meta["hours"]
    key = np.where(complete, "complete", np.where(names == "ETHDOWN", "ETHDOWN", "other_short"))
    known = {s: key[asset] == s for s in PARTS}
    yes = z["y"] > 1
    p = {k[3:]: v.astype("d") for k,v in z.items() if k.startswith("p__")}
    p["X"], p["T0"], p["T"] = p["raw"], p["base"], p["word"]
    for name in ("T", "T0", "repeat", "shape", "ratio", "vol", "risk", "candle"):
        p["M" if name == "T" else "M_" + name] = .75 * p["X"] + .25 * p[name]
    loss = {k: np.square(p[k] - yes) for k in sorted({s for pair in ARMS for s in pair})}
    by_market = {k: np.bincount(asset, v, minlength=len(names)) for k, v in loss.items()}

    # The same circular 168-hour time blocks are used for every asset, arm and cut.
    def boot(x):
        full = cal.total(x)
        return np.stack([cal.resample(v) for v in full[:, active].T])

    count = boot(np.ones(len(asset)))
    masks = {
        "original": active, "omit_ETHDOWN": active & (names != "ETHDOWN"),
        "complete": complete, "equal": active,
    }
    samples = {k: {} for k in masks}
    for arm, arr in loss.items():
        sums = boot(arr)
        for k, keep in masks.items():
            if k == "equal":
                # First average each included market over its own sampled hours.
                good = np.all(count > 0, axis=0)
                draws = np.full(count.shape[1], np.nan)
                draws[good] = (sums[:, good] / count[:, good]).mean(0)
                obs = np.mean(by_market[arm][keep] / n[keep])
            else:
                rows = keep[active]
                draws = sums[rows].sum(0) / count[rows].sum(0)
                obs = by_market[arm][keep].sum() / n[keep].sum()
            samples[k][arm] = obs, draws
    info = dict(
        n=int(len(asset)), hours=meta["hours"], events=int(yes.sum()),
        unavailable=names[~active].tolist(), markets=int(active.sum()),
        partial=names[active & ~complete].tolist(), complete=names[complete].tolist(),
    )
    results = dict(panel=info, scenarios={}, contributions={}, months={})
    for k, keep in masks.items():
        results["scenarios"][k] = dict(
            n=int(n[keep].sum()), markets=int(keep.sum()),
            pairs={a+"/"+b: assess(samples[k][a], samples[k][b]) for a,b in ARMS},
        )
    # Post-hoc timing check. No future availability enters any prediction.
    # Give every cutoff an identical calendar window. Later origins never
    # influence bootstrap membership or the choice of models.
    tail, before, contemporaries = (np.zeros(len(asset), bool) for _ in range(3))
    for i in np.flatnonzero(active & ~complete):
        ix = asset == i
        last = int(time[ix].max())
        window = (time > last - 168 * 3600) & (time <= last)
        tail |= ix & window
        before |= ix & ~window
        contemporaries |= complete[asset] & window
    timing = {}
    other = ~tail
    hours = cal.resample(cal.total(other).sum(1))
    draws = {
        k: (v[other].mean(), cal.resample(cal.total(v * other).sum(1)) / hours)
        for k,v in loss.items()
    }
    for stage, mask in (("exiting_last_week", tail), ("exiting_earlier", before),
                        ("complete_same_time", contemporaries)):
        timing[stage] = dict(
            n=int(mask.sum()), events=int(yes[mask].sum()),
            rows={k: dict(brier=v[mask].mean(), mean_p=p[k][mask].mean()) for k,v in loss.items()},
            gain={a+"/"+b: (loss[b][mask]-loss[a][mask]).sum()/len(asset) for a,b in ARMS},
        )
    timing["omit_last_week"] = {a+"/"+b: assess(draws[a],draws[b]) for a,b in ARMS}
    results["exit_check"] = timing
    coverage = json.loads((HERE.parents[2]/group/"records"/"coverage.json").read_text())
    observations = []
    for i,name in enumerate(names):
        ids = np.flatnonzero(asset == i)
        end = coverage[name][-1]
        row = dict(
            group=group, market=name, kind=key[i] if len(ids) else "absent", n=len(ids),
            first=utc(time[ids[0]]) if len(ids) else "", last=utc(time[ids[-1]]) if len(ids) else "",
            events=int(yes[ids].sum()),
            last_settle=utc(int(time[ids[-1]])+3900) if len(ids) else "",
            end=utc(end["finish"]), archive=end["reason"],
            last_week=int(tail[ids].sum()), last_week_events=int((tail[ids] & yes[ids]).sum()),
        )
        for a,b in ARMS:
            row[a+"/"+b] = (by_market[b][i] - by_market[a][i]) / n[i] if len(ids) else ""
        observations.append(row)
    period, tag = np.unique(cal.month[cal.row], return_inverse=True)
    monthly = [dict(group=group, period=str(m), n=int((tag == j).sum()),
                    markets=len(np.unique(asset[tag == j])), events=int(yes[tag == j].sum()))
               for j, m in enumerate(period)]
    for a,b in ARMS:
        name = a + "/" + b
        change = loss[b] - loss[a]
        results["contributions"][name] = {
            k: dict(n=int(mask.sum()), gain=change[mask].sum()/len(yes))
            for k,mask in known.items()
        }
        num = np.bincount(tag, change)
        den = np.bincount(tag, loss[b])
        gains = 100*num/den
        omitted = 100 * (num.sum()-num) / (den.sum()-den)
        results["months"][name] = dict(
            n=len(gains), positive=int((num>0).sum()), median=np.median(gains),
            loo=[omitted.min(), omitted.max()],
        )
        for row, g in zip(monthly, gains):
            row[name] = g
    bills = alerts(group, cal, time, asset, p, yes, {
        "all": np.ones(len(asset), bool), "omit_last_week": other, "complete": complete[asset]
    })
    return results, observations, monthly, bills


def main():
    panels, assets, monthly, bills = {}, [], [], []
    for g in GROUPS:
        result, rows, tt, b = panel(g)
        bills.extend(b)
        panels[g] = result
        assets.extend(rows)
        monthly.extend(tt)
    combined = {}
    for kind in SCENARIOS:
        def fetch(g, k):
            return panels[g]["scenarios"][kind]["pairs"][k]

        keys = [a+"/"+b for a,b in PRIMARY]
        worst = [max(fetch(g, k)["p"] for g in GROUPS) for k in keys]
        combined[kind] = {}
        for key, p, adj in zip(keys, worst, holm(worst)):
            lower = min(fetch(g, key)["ci"][0] for g in GROUPS)
            combined[kind][key] = dict(
                larger_p=p, holm=adj, holds=bool(adj < .05 and lower > 0)
            )
            print(kind, key, *(round(float(fetch(g,key)["pct"]), 4) for g in GROUPS),
                  round(adj, 4), combined[kind][key]["holds"])
    ans = dict(combined=combined, groups=panels)
    (HERE / "scores.json").write_text(
        json.dumps(ans, indent=1, ensure_ascii=False, allow_nan=False, default=lambda x:x.tolist())+"\n",
        encoding="utf-8",
    )
    for name, rows in (("markets", assets), ("months", monthly), ("alerts60", bills)):
        with (HERE/(name+".csv")).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
