"""Evaluate each archive separately, then compare predeclared W contrasts."""

from __future__ import annotations

import argparse
import json
import resource
import time

import numpy as np

from diagnostic import decompose, risk_bands, risk_brier
from ensemble import compare
from inference import attribution, pair, potentials, rank_pair, revision, split_pair
from online import replay
from panel_data import GROUPS, OTHERS, OUT, PRIMARY, ROOT, load, stats

PAV_REPS = 2000
METHODS = ("issued", "common", "adjusted")


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    if isinstance(x, np.ndarray):
        return rounded(x.tolist())
    if isinstance(x, np.generic):
        return rounded(x.item())
    if isinstance(x, float):
        return round(x, 10)
    return x


def save(name, obj):
    (ROOT / (name + ".json")).write_text(
        json.dumps(rounded(obj), allow_nan=False, ensure_ascii=False, separators=(",", ":"))
        + "\n"
    )


def correct(t, y, probs):
    common = {}
    local = {}
    logs = {}
    for arm, p in probs.items():
        common[arm], local[arm], logs[arm] = replay(t, p, y)
    return dict(issued=probs, common=common, adjusted=local), logs


def score_dict(t, y, preds, anchor):
    out = {}
    for label, probs in preds.items():
        models = {}
        diffs = {}
        primary = {}
        for key, p in probs.items():
            m = decompose(p, y)
            if label != "issued":
                m.pop("steps")
            m.update(bands=risk_bands(p, y), anchor=risk_bands(p, y, anchor))
            models[key] = m
        for a, b in PRIMARY + OTHERS:
            k = a + "/" + b
            p, r = probs[a], probs[b]
            loss, ref = (p - y) ** 2, (r - y) ** 2
            diffs[k] = pair(loss, ref, t, (a, b) in PRIMARY)
            if (a, b) not in PRIMARY or label == "common":
                continue
            bands = []
            for lo, hi in [
                (0.0, 0.05),
                (0.05, 0.1),
                (0.1, 0.2),
                (0.2, 0.5),
                (0.5, 1.01),
                (0.2, 1.01),
            ]:
                sel = (anchor >= lo) & (anchor < hi)
                result = pair(np.where(sel, loss, np.nan), np.where(sel, ref, np.nan), t)
                bands.append(dict(lo=lo, hi=hi, **result))
            primary[k] = dict(
                high=pair(risk_brier(p, y), risk_brier(r, y), t),
                rank=rank_pair(p, r, y, t),
                revision=revision(p, r, y),
                meanSplit=split_pair(p, r, y, t),
                byK=bands,
            )
        out[label] = dict(models=models, diffs=diffs, detail=primary)
    return out


def controls(t, y, preds):
    q = preds["issued"]
    out = {}
    for label in ("common", "adjusted"):
        out[label] = {
            k: pair((p - y) ** 2, (q[k] - y) ** 2, t, True) for k, p in preds[label].items()
        }
    return out


def cal_sensitivity(t, y, preds):
    p = preds["issued"]
    out = {}
    for half in (7, 28):
        z = {}
        for k in ("word", "base", "raw_word", "raw"):
            _, v, _ = replay(t, p[k], y, half=half)
            z[k] = (v - y) ** 2
        out[str(half)] = {a + "/" + b: pair(z[a], z[b], t) for a, b in PRIMARY}
        out[str(half)].update({k: pair(score, (p[k] - y) ** 2, t) for k, score in z.items()})
    return out


def diagnostics(t, y, preds, summary):
    out = {}
    d = preds["issued"]
    m = summary["issued"]["models"]
    for a, b in PRIMARY:
        out[a + "/" + b] = attribution(
            potentials(d[a], y, t, PAV_REPS), potentials(d[b], y, t, PAV_REPS), m[a], m[b]
        )
    return out


def severity(f):
    """A second physical threshold. Only the two IPD arms retain mixture params everywhere."""
    t = f.t
    y = np.where(np.isfinite(f.actual), f.actual > 2, np.nan)
    heads, _ = correct(t, y, {k: p.astype(float) for k, p in f.upper.items()})
    out = {}
    for label, probs in heads.items():
        out[label] = dict(
            pair=pair((probs["word"] - y) ** 2, (probs["base"] - y) ** 2, t),
            risk={a: np.nanmean(p) for a, p in probs.items()},
        )
    out.update(
        events=int(np.nansum(y)),
        upperCRPS={
            a + "/" + b: pair(f.twcrps[a].astype(float), f.twcrps[b].astype(float), t)
            for a, b in PRIMARY
        },
    )
    return out


def primary(stat):
    tests = [stat["arms"]["adjusted"]["diffs"][a + "/" + b] for a, b in PRIMARY]
    tests += [stat["change"]["adjusted"][arm] for names in PRIMARY for arm in names]
    return tests


def family(groups):
    data = {group: json.loads((ROOT / (group + ".json")).read_text()) for group in groups}
    tests = [r for stat in data.values() for r in primary(stat)]
    for test, adjusted in zip(tests, stats.holm([v["p"] for v in tests])):
        test["holm"] = adjusted
    return data


def run(group):
    start = time.monotonic()
    f = load(group)
    t, y = f.t, f.y
    p = {a: m.astype(float) for a, m in f.probs.items()}
    n = np.isfinite(y).sum()
    info = dict(
        group=group,
        first=t[0],
        last=t[-1],
        hours=len(t),
        markets=f.assets,
        n=n,
        eligible=y.size,
        events=int(np.nansum(y)),
        assetHours=np.isfinite(y).sum(0),
    )
    print(group, n, info["events"], flush=True)
    preds, log = correct(t, y, p)
    root = OUT / group
    root.mkdir(exist_ok=True, parents=True)
    np.savez(
        root / "replay.npz",
        t=t,
        assets=f.assets,
        **{method + "__" + arm: v for method, d in preds.items() for arm, v in d.items()},
        **{"updates__" + arm: v for arm, v in log.items()},
    )
    print("calibrated", round(time.monotonic() - start, 2), flush=True)
    stat = dict(
        info=info, arms=score_dict(t, y, preds, p["candle"]), change=controls(t, y, preds)
    )
    for q in primary(stat):
        print("primary", round(q["pct"], 3), np.round(q["ci"], 3), flush=True)
    stat["severity"] = severity(f)
    stat["member"] = compare(f)
    stat["sensitivity"] = cal_sensitivity(t, y, preds)
    print("controls", round(time.monotonic() - start, 2), flush=True)
    stat["attribution"] = diagnostics(t, y, preds, stat["arms"])
    save(group, stat)
    print(
        "done",
        round(time.monotonic() - start, 2),
        "peak MiB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=GROUPS)
    args = parser.parse_args()
    run(args.group)
