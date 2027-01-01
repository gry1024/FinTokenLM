"""Source-month encoding, two calibration months, then hourly forecasts on separate assets."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from dispatch import coding, storage
import numpy as np
from threadpoolctl import threadpool_limits
from engine.market import CACHE, GATE, save
from engine.codec import assign
from context.learn import producers, interval
from context import levels
from grammar.order import names, source, visible
from cohort.panel import periods, lexicon, specs
from development.source import historical
from language.tape import raw_features, rolling
from language.lexicon import Lexicon, project


def model(group, m):
    lex = Lexicon() if m == "blind" else lexicon(group, m)
    return lex.d, specs(group, m)


def observe(raw, lo, stop, step, lex, ctrl, keep_specialists=False):
    """Origin times in [lo,stop). No settlement, no index after the last requested origin."""
    b, t, u = raw
    first = max(0, np.searchsorted(t, lo) - 72)
    end = np.searchsorted(t, stop)
    b, t = b[first:end], t[first:end]
    i = np.flatnonzero((t >= lo) & (t % step == 0))
    if len(i) == 0 or i[0] < 11 or np.any(np.diff(t) != 300):
        raise ValueError("missing historical window")
    x = raw_features(b, u)[0][i]
    n = (b[:, 4] / u[2]).astype("f").astype(float)
    logn = np.log(0.1 + rolling(n, 12)[i] / 12)
    r = levels.score(ctrl["past"], x)
    side = np.column_stack(
        [levels.encode(ctrl["past"], r), np.searchsorted(ctrl["cuts"]["n"], logn)]
    ).astype("i4")
    h = ((x - lex["xmean"]) / lex["xsd"]).clip(-5.0, 5.0)
    z = project(h, lex)
    fields = lex["fields"].tolist()
    a = [fields.index("amplitude12>" + str(v)) for v in (0.45, 0.65, 0.85, 1.0, 1.3, 1.6, 2.2, 3.0)]
    p = coding.project(z[:, a], z[:, fields.index("count12>1.75")], r, GATE)
    data = dict(t=t[i], side=side, p=p)
    v = ((z - lex["center"]) * lex["factor"]).astype("f")
    data["w"] = assign(v, lex["book"]).astype("u1")
    data["shape"] = assign(h, lex["shape"]).astype("u1")
    dedicated = np.column_stack([levels.score(ctrl[k], x) for k in ("risk", "count")])
    risk = levels.encode(ctrl["risk"], dedicated[:, 0])
    speed = levels.encode(ctrl["count"], dedicated[:, 1])
    data["private"] = (risk.astype("u2") << 5) + speed
    if keep_specialists:
        data["specialists"] = dedicated.astype(float)
    return data


def settle(raw, issued):
    """Forward labels only. First post-issue block is the five-minute buffer."""
    b, t, u = raw
    ix = np.searchsorted(t, issued)
    if (
        ix[0] < 11
        or ix[-1] + 13 >= len(t)
        or np.any(t[ix] != issued)
        or np.any(t[ix + 13] != issued + 3900)
    ):
        raise ValueError("incomplete settlement")
    start = max(0, ix[0] - 72)
    cut = b[start : ix[-1] + 14]
    i = ix - start
    v = (cut[:, 11] / u[0]).astype("f")
    n = (cut[:, 4] / u[2]).astype("f").astype(float)
    rv = levels.hourly_y(v[:, None], i)
    count = rolling(n, 12) / 12.0
    speed = (count[i + 13] + 0.2) / (count[i] + 0.2)
    out = np.column_stack([rv, speed])
    return out, (out > [1.0, 1.75]).astype(float)


def training(group, m, lex, ctrl, vocab):
    left, right = (-3, -2) if vocab else (-2, 0)
    lo, hi = interval(m, left), interval(m, right)
    parts = []
    for sym in producers(m):
        if group == "early" and vocab:
            raw = historical(group, m, sym, "vocab")[0]
        else:
            raw = source(group, m, sym)
        d = observe(raw, lo, hi - 3899, 300, lex, ctrl, keep_specialists=vocab)
        if not vocab:
            d["y"] = settle(raw, d["t"])[1]
        parts.append(d)
    return {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}


def fit(group, m, lex, ctrl):
    a = training(group, m, lex, ctrl, True)
    spec = coding.vocabulary(a["p"], a["side"])
    spec.update(
        vocab_rows=len(a["t"]),
        calibrated_at=interval(m, 0),
        R=ctrl["past"]["cuts"],
        N=ctrl["cuts"]["n"],
    )
    coding.prototype(spec, a)
    del a
    b = training(group, m, lex, ctrl, False)
    spec["calibration_rows"] = len(b["t"])
    y = b.pop("y")
    return coding.calibrate(spec, b, y)


def forecast(raw, lo, stop, lex, ctrl, spec, step=3600):
    if lo < int(spec["calibrated_at"]):
        raise ValueError("forecast precedes the calibration cutoff")
    d = observe(raw, lo, stop, step, lex, ctrl)
    return dict(t=d["t"], **coding.predict(spec, d))


def run(group, m, path):
    lex, ctrl = model(group, m)
    spec = fit(group, m, lex, ctrl)
    assets = names(group)
    rows = []
    for j, sym in enumerate(assets):
        entry = visible(group, m, sym)
        if entry is None:
            continue
        raw, lo, hi = entry
        d = forecast(raw, lo, hi - 3899, lex, ctrl, spec)
        d["outcomes"], d["y"] = settle(raw, d["t"])
        rows.append((j, d))
    t = np.unique(np.concatenate([d["t"] for _, d in rows]))
    data = dict(t=t, assets=np.asarray(assets), **spec)
    for k, v in rows[0][1].items():
        if k == "t":
            continue
        shape = (len(t), len(assets), *v.shape[1:])
        data[k] = (
            np.full(shape, -1, dtype=np.int16) if v.dtype.kind in "iu" else np.full(shape, np.nan)
        )
    for j, d in rows:
        ix = np.searchsorted(t, d.pop("t"))
        for k, v in d.items():
            data[k][ix, j] = v
    mask = np.isfinite(data["y"][..., 0])
    save(path, **data, valid=mask)
    print(group, m, int(mask.sum()), path, flush=True)
    return storage.export(path.parent, m, lex, ctrl, dict(data, valid=mask))


def summary(files):
    """Equal asset-hour Brier, plus 3 reviews per task per timestamp with fractional ties."""
    total = {key: np.zeros(4) for key in coding.WIDTH}
    count = hours = 0
    for path in files:
        with np.load(path) as f:
            valid = f["valid"]
            y = f["y"]
            count += int(valid.sum())
            hours += len(y)
            for k in total:
                p = f["p__" + k]
                total[k][:2] += ((p[valid] - y[valid]) ** 2).sum(0)
                ranked = np.where(valid[..., None], p, -np.inf)
                slots = np.minimum(valid.sum(1), 3)
                boundary = np.sort(ranked, axis=1)[np.arange(len(p)), -slots]
                high = ranked > boundary[:, None]
                tied = ranked == boundary[:, None]
                share = (slots[:, None] - high.sum(1)) / tied.sum(1)
                weights = high + tied * share[:, None]
                total[k][2:] += np.nansum(weights * y, axis=(0, 1))
    for key, a in total.items():
        gain = 100 * (1 - a[:2] / total["none"][:2])
        yield dict(
            name=key,
            bits=coding.WIDTH[key],
            hours=hours,
            observations=count,
            risk=a[0] / count,
            speed=a[1] / count,
            risk_gain=gain[0],
            speed_gain=gain[1],
            gain=gain.mean(),
            top3_risk=a[2] / hours,
            top3_speed=a[3] / hours,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=("client", "blind", "cohort", "early"))
    parser.add_argument("--out", type=Path, default=CACHE / "dispatch")
    parser.add_argument("--periods", nargs="+")
    args = parser.parse_args()
    folder = args.out / args.group
    months = ["blind"] if args.group == "blind" else periods(args.group)
    wanted = args.periods or months
    if not set(wanted) <= set(months):
        parser.error("unknown period for this group")
    files = []
    costs = []
    for m in wanted:
        path = folder / (m + ".npz")
        costs.extend(run(args.group, m, path))
        files.append(path)
    if not args.periods:
        storage.report(folder, costs)
        report = list(summary(files))
        with open(folder / "scores.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(report[0]))
            w.writeheader()
            w.writerows(report)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
