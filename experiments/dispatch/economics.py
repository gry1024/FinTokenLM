"""Paired non-inferiority margins for the same two readers and time blocks."""

from __future__ import annotations
import sys, argparse, csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from cohort.results import panel
from cohort.panel import store
from study.stats import align, starts, sums, holm, write, paired
from engine.market import CACHE
from dispatch.coding import WIDTH
from dispatch.run import summary

CONT = "project_continuous"
MAIN = "project_parity_logistic"
CONTROL = ("w_logistic", "project_local23_logistic", "project_local55_logistic", CONT)


def limits(sample, effect):
    sample = np.asarray(sample)
    return dict(
        value=effect,
        ci=np.quantile(sample, [0.025, 0.975], axis=0).T,
        p=(1 + np.sum(np.abs(sample - effect) >= np.abs(effect), axis=0)) / (1 + len(sample)),
    )


def three(x):
    return np.concatenate([x, x.mean(-1, keepdims=True)], axis=-1)


def totals(d):
    mask = d["valid"]
    y = (d["outcomes"] > [1.0, 1.75]).astype(float)
    t = d["t"]
    obs = np.where(mask[:, :, None], y, np.nan)
    loss = {}
    trade = {}
    for key in WIDTH:
        p = d["p__" + key]
        if not np.array_equal(np.isfinite(p).all(-1), mask):
            raise ValueError("missing outcome/forecast pair")
        a = np.where(mask[:, :, None], (p - y) ** 2, 0)
        loss[key] = a.sum(1)
        trade[key] = a.sum(0)
    return obs, loss, trade


def confidence(t, l, block=168, reps=6000):
    idx, n = align(t)
    chosen = starts(n, block, reps, 22017 + block)

    def sample(z):
        r = []
        for v in z.T:
            x = np.zeros(n)
            x[idx] = v
            r.append(sums(x, chosen, block))
        return np.column_stack(r)

    base = sample(l["none"])
    total = l["none"].sum(0)
    gains = {}
    point = {}
    for key, s in l.items():
        gains[key] = three(100 * (1 - sample(s) / base))
        point[key] = three(100 * (1 - s.sum(0) / total))
    info = {k: limits(gains[k], point[k]) for k in l}
    pairs = {k: limits(gains[MAIN] - gains[k], point[MAIN] - point[k]) for k in l if k != MAIN}
    for k, p in zip(CONTROL, holm([pairs[k]["p"][2] for k in CONTROL])):
        pairs[k]["holm"] = p
    margin = {}
    for tag, r in (("primary", np.array([0.8, 0.8, 0.9])), ("95", 0.95), ("100", 1.0)):
        margin[tag] = limits(gains[MAIN] - r * gains[CONT], point[MAIN] - r * point[CONT])
    ok = bool((info[CONT]["value"][:2] > 0).all() and np.all(margin["primary"]["ci"][:, 0] > 0))
    return dict(gains=info, pairs=pairs, retention=margin, meets=ok)


def summarize(g):
    d = panel(g, "dispatch")
    y, l, a = totals(d)
    n = int(d["valid"].sum())
    z = dict(
        group=g,
        assets=d["assets"],
        months=d["months"],
        n=n,
        hours=len(d["t"]),
        positive=np.nansum(y, axis=(0, 1)),
        weeks={},
        components=["risk", "speed", "mean"],
        model={},
    )
    for k in WIDTH:
        s = l[k]
        m = d["month"]
        monthly = [
            three(100 * (1 - s[m == i].sum(0) / l["none"][m == i].sum(0)))
            for i, _ in enumerate(d["months"])
        ]
        den = a["none"]
        asset = [three(100 * (1 - b / r)).tolist() if np.min(r) > 0 else None for b, r in zip(a[k], den)]
        omit = three(100 * (1 - (a[k].sum(0) - a[k]) / (den.sum(0) - den)))
        z["model"][k] = dict(
            bits=WIDTH[k],
            loss=s.sum(0) / n,
            monthly=monthly,
            asset=asset,
            omit=[omit.min(0), omit.max(0)],
        )
    for block in (24, 72, 168):
        z["weeks"][str(block)] = confidence(d["t"], l, block)
    result = z["weeks"]["168"]
    for k in ("w", "shape", "w_logistic", "exact_private_logistic", MAIN, *CONTROL[1:]):
        print(g, k, "G", np.round(result["gains"][k]["value"], 4), flush=True)
    for k in CONTROL:
        p = result["pairs"][k]
        print(
            "vs",
            k,
            round(p["value"][2], 4),
            np.round(p["ci"][2], 4),
            "Holm",
            round(p["holm"], 4),
            flush=True,
        )
    print("retained", result["meets"], np.round(result["retention"]["primary"]["ci"], 4), flush=True)
    write(store(g) / "summary-dispatch.json", z)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="+", choices=["blind", "client", "cohort", "early"])
    args = p.parse_args()
    for g in args.groups:
        summarize(g)
