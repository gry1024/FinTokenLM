"""Apply locked reader files to new markets. No fitting, downloads or writes to any source folder."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from report import draws, save

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "network"))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parent / "network") / _sub)) if (Path(HERE.parent / "network") / _sub).is_dir() else None
from panel import BASE, CACHE, FIELD, lexicon, observe, scale, settle
from bridge import local, shift
from receive import unpack
from language.tape import raw_features
from engine.codec import assign
from exp.window import date, PERIODS
from context.levels import score
import quantizer as codec

OLD = HERE / "results" / "modern"
OUTPUT = HERE / "results" / "transfer"
LOCK = HERE / "迁移锁定.json"
NAMES = ("none", "W", "D5", "Grid", "J32")


def fingerprint():
    def digest(p):
        return sha256(p.read_bytes()).hexdigest()

    files = [HERE / p for p in ("transfer.py", "quantizer.py", "report.py", "迁移预设.md")]
    files += [OLD / f / f"{m}.npz" for f in ("fixed", "wire") for m in PERIODS]
    result = {str(p.relative_to(HERE)): digest(p) for p in files}
    for k in ("panel.py", "receive.py", "bridge.py"):
        result["experiments/network/" + k] = digest(HERE.parent / "network" / k)
    for k in (
        "src/engine/market.py",
        "src/engine/codec.py",
        "src/language/tape.py",
        "src/language/lexicon.py",
        "src/context/levels.py",
    ):
        result["field/" + k] = digest(FIELD / k)
    for m in PERIODS:
        result[m + "/lexicon.npz"] = digest(CACHE / "walk" / m / "sequence" / "lexicon.npz")
    return result


def load_spec(m):
    with np.load(OLD / "wire" / f"{m}.npz") as z, np.load(OLD / "fixed" / f"{m}.npz") as more:
        return dict(z), dict(more)


def months(path, m, sym):
    def slab(k):
        val = str(np.datetime64(m, "M") + k)
        with np.load(path / "blocks" / f"{sym}-{val}.npz") as z:
            return z["b"], z["t"]

    ref, t0 = slab(-4)
    if t0[0] != date(m, -4) + 300 or t0[-1] != date(m, -3) or np.any(np.diff(t0) != 300):
        raise ValueError((m, sym, "scale month"))
    unit = scale(ref)
    prev, before = slab(-1)
    latest, now = slab(0)
    if before[-1] != date(m) or now[0] != date(m) + 300:
        raise ValueError((m, sym, "issue window"))
    return np.vstack([prev[-372:], latest]), np.r_[before[-372:], now], unit


def senders(w, f):
    shared = {}
    for key in NAMES[1:]:
        if key == "J32":
            ids = unpack(w["frames"])
            table = w["cross_lookup"]
        else:
            ids = unpack(f[key + "_frames"])
            table = f[key + "_lookup"]
        shared[key] = table[ids].mean(1)
    return shared


def apply(feed, t, x, external, lex, w, f):
    """One strictly historical market stream. No labels in this interface."""
    b, stamp, u = feed
    ix = np.searchsorted(stamp, t)
    if not np.array_equal(stamp[ix], t) or ix[0] < 287:
        raise ValueError("source order")
    b, stamp = b[: ix[-1] + 1], stamp[: ix[-1] + 1]
    features = observe((b, stamp, u), t, lex, None, False)
    raw = raw_features(b[ix[0] - 72 :], u)[0][ix - ix[0] + 72]
    r = np.searchsorted(w["cuts"], score(dict(kind="past"), raw))
    z = features["z"]
    axes = np.column_stack(codec.axes(z, w))
    left, right = f["grid"]
    h = np.floor((axes - left) / (right - left) * [8, 4]).clip(0, [7, 3]).astype(int)
    ids = dict(
        J32=codec.encode(z, w),
        W=assign(z, lex["book"]),
        D5=codec.fixed(raw[:, 4::16].mean(1, dtype=float)),
        Grid=h[:, 0] * 4 + h[:, 1],
    )
    own = {"none": f["base"][r]}
    distant = {"none": x}
    matrix = local(dict(t=t, **{k: v[:, None, :] for k, v in features.items()}))
    norm = ((matrix - w["cross_mu"]) / w["cross_sd"]).clip(-4.0, 4.0)
    for k in NAMES[1:]:
        table = w["local_J32"] if k == "J32" else f[k + "_local"]
        gamma = w["cross_beta"] if k == "J32" else f[k + "_beta"]
        own[k] = table[r, ids[k]]
        discounted = gamma[0] + norm @ gamma[1:]
        distant[k] = shift(x, external[k] - discounted, w["cross_rate"])
    return (
        {
            key: np.column_stack([p[k] for k in NAMES])
            for key, p in [("local", own), ("cross", distant)]
        },
        ids["J32"],
        r,
    )


def calculate(path, m):
    w, f = load_spec(m)
    lex = lexicon("client", m).d
    expected = w["t"]
    impact = senders(w, f)
    with np.load(path / "forecasts" / m / "v1.npz") as z:
        t, assets, px = z["t"], z["assets"], z["p__raw"].astype(float)
        original = z["y"] if "y" in z else None
    if (
        not np.array_equal(t, expected)
        or set(BASE) & set(assets)
        or len(set(assets)) != len(assets)
    ):
        raise ValueError((m, "calendar or source intersection"))
    pred = {role: np.full((*px.shape, len(NAMES)), np.nan) for role in ("local", "cross")}
    y = np.full(px.shape, np.nan)
    words = np.full(px.shape, -1, dtype="i1")
    side = np.full(px.shape, -1, dtype="i1")
    for j, sym in enumerate(assets):
        keep = np.isfinite(px[:, j])
        if not keep.any():
            if (path / "blocks" / f"{sym}-{m}.npz").is_file():
                with np.load(path / "blocks" / f"{sym}-{m}.npz") as z:
                    if len(z["t"]) and z["t"][-1] >= int(t[0]) + 3900:
                        raise ValueError((m, sym, "missing all upstream predictions"))
            continue
        feed = months(path, m, str(sym))
        if not np.array_equal(t + 3900 <= int(feed[1][-1]), keep):
            raise ValueError((m, sym, "coverage differs"))
        p, c, r = apply(
            feed, t[keep], px[keep, j], {k: v[keep] for k, v in impact.items()}, lex, w, f
        )
        for k in p:
            pred[k][keep, j] = p[k]
        words[keep, j] = c
        side[keep, j] = r
        y[keep, j] = settle(feed, t[keep]) > 1.0
    if original is not None:
        if not np.array_equal(np.isfinite(original), np.isfinite(y)) or not np.array_equal(
            original > 1.0, y == 1
        ):
            raise ValueError((m, "settlement mismatch"))
    return dict(t=t, assets=assets, y=y, code=words, R=side, **pred)


def metrics(rows, role):
    y = rows["y"]
    p = rows[role]
    n = np.isfinite(y)
    if not (np.isfinite(p) == n[:, :, None]).all():
        raise ValueError("prediction coverage")
    if not n.any() or np.any((p[n] < 0) | (p[n] > 1)):
        raise ValueError("invalid probabilities")
    loss = np.where(n[:, :, None], np.square(p - y[:, :, None]), 0.0)
    hourly = loss.sum(1)
    byasset = loss.sum(0)
    estimates = byasset.sum(0) / n.sum()
    seen = n.any(0)
    equal = (byasset[seen] / n.sum(0)[seen, None]).mean(0)
    simulated = draws(rows["t"], n.sum(1), hourly)
    base = 0
    ref = NAMES.index("W" if role == "local" else "D5")
    j = NAMES.index("J32")
    tests = []
    for label, a in (("positive", 0.0), ("retained80", 0.8)):
        value = (1 - a) * estimates[base] + a * estimates[ref] - estimates[j]
        dist = (1 - a) * simulated[:, base] + a * simulated[:, ref] - simulated[:, j]
        prob = (1 + np.sum((dist - value) >= value)) / 6001
        lo, hi = np.quantile(dist, [0.025, 0.975])
        tests.append(
            dict(
                role=role,
                question=label,
                reference=NAMES[ref if a else base],
                n=int(n.sum()),
                base=estimates[base],
                ref=estimates[ref],
                J=estimates[j],
                margin=value,
                low=lo,
                high=hi,
                p=prob,
                retained=100 * (estimates[base] - estimates[j]) / (estimates[base] - estimates[ref])
                if estimates[base] > estimates[ref]
                else None,
            )
        )
    checks = []
    summaries = []
    for k, name in enumerate(NAMES):
        if k != j:
            low, high = np.quantile(100 * (1 - simulated[:, j] / simulated[:, k]), [0.025, 0.975])
            delta = estimates[k] - estimates[j]
            shift = simulated[:, k] - simulated[:, j]
            p2 = (1 + (np.abs(shift - delta) >= abs(delta)).sum()) / 6001
            checks.append(
                dict(
                    role=role,
                    ref=name,
                    exploratory_p=p2,
                    gain=100 * (1 - estimates[j] / estimates[k]),
                    low=low,
                    high=high,
                    wins=int((byasset[:, j] < byasset[:, k]).sum()),
                    markets=int(seen.sum()),
                )
            )
        row = dict(
            role=role,
            key=name,
            n=n.sum(),
            events=np.nansum(y),
            predicted=np.nansum(p[:, :, k]),
            brier=estimates[k],
            gain=100 * (1 - estimates[k] / estimates[0]),
            equal_brier=equal[k],
            equal_gain=100 * (1 - equal[k] / equal[0]),
        )
        for threshold in (10, 20):
            fire = p[:, :, k] >= threshold / 100
            row[str(threshold) + "_tp"] = int((fire & (y == 1)).sum())
            row[str(threshold) + "_fp"] = int((fire & (y == 0)).sum())
        summaries.append(row)
    return tests, checks, summaries, hourly


def run(path, check_only=False, out=OUTPUT, retain=False):
    units = []
    months_out = []
    for m in PERIODS:
        r = calculate(path, m)
        for role in ("local", "cross"):
            loss = np.nansum(np.square(r[role] - r["y"][:, :, None]), axis=(0, 1))
            count = int(np.isfinite(r["y"]).sum())
            months_out.append(dict(month=m, role=role, n=count, **dict(zip(NAMES, loss))))
        units.append(r)
        print(m, count, flush=True)
    if any(not np.array_equal(r["assets"], units[0]["assets"]) for r in units):
        raise ValueError("unequal grids")
    rows = {k: np.concatenate([v[k] for v in units]) for k in units[0] if k != "assets"}
    rows["assets"] = units[0]["assets"]
    tests = []
    extra = []
    summaries = []
    byasset = []
    stream = dict(
        t=rows["t"],
        n=np.isfinite(rows["y"]).sum(1),
        events=np.nansum(rows["y"], axis=1),
        keys=np.array(NAMES),
    )
    for role in ("local", "cross"):
        a, b, c, l = metrics(rows, role)
        stream[role] = l
        if check_only:
            with np.load(OLD / f"cohort_{role}.npz") as old:
                np.testing.assert_array_equal(old["assets"], rows["assets"])
                np.testing.assert_array_equal(old["t"], rows["t"])
                for j, key in enumerate(NAMES):
                    target = old["loss"][:, old["key"].tolist().index(key)]
                    np.testing.assert_allclose(l[:, j], target, atol=1.0e-10, rtol=0)
        tests += a
        extra += b
        summaries += c
        for j, sym in enumerate(rows["assets"]):
            actual = rows["y"][:, j]
            values = np.nansum((actual[:, None] - rows[role][:, j]) ** 2, axis=0)
            byasset.append(
                dict(
                    asset=sym,
                    role=role,
                    n=int(np.isfinite(actual).sum()),
                    events=np.nansum(actual),
                    **dict(zip(NAMES, values)),
                )
            )
    floor = 0.0
    for j, t in enumerate(sorted(tests, key=lambda r: r["p"])):
        floor = max(floor, min(1.0, (4 - j) * t["p"]))
        t["holm"] = floor
        t["pass"] = int(
            t["margin"] > 0
            and floor < 0.05
            and (t["question"] == "positive" or t["ref"] < t["base"])
        )
        print(t["role"], t["question"], round(t["margin"], 9), round(floor, 6), t["pass"])
    if check_only:
        print("original cohort replay matched both readers at all origins. No files written.")
        return
    out.mkdir(parents=True, exist_ok=True)
    for name, table in [
        ("primary", tests),
        ("comparisons", extra),
        ("scores", summaries),
        ("months", months_out),
        ("markets", byasset),
    ]:
        save(out / (name + ".csv"), table)
    np.savez_compressed(out / "paired.npz", **stream)
    if retain:
        np.savez_compressed(out / "rows.npz", keys=np.array(NAMES), **rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("cohort-check", "transfer", "lock"))
    p.add_argument("--path", type=Path, default=CACHE / "transfer")
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--retain", action="store_true")
    opt = p.parse_args()
    with threadpool_limits(1):
        if opt.action == "cohort-check":
            run(CACHE / "cohort", True)
        elif opt.action == "lock":
            with LOCK.open("x", encoding="utf-8") as f:
                json.dump(fingerprint(), f, indent=1, ensure_ascii=False)
                f.write("\n")
        else:
            if fingerprint() != json.loads(LOCK.read_text()):
                raise RuntimeError("different locked definitions")
            run(opt.path, False, opt.output, opt.retain)
