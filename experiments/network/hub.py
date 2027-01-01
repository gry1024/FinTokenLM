"""Exploratory check with a single common symbol and an already calibrated receiver."""

from __future__ import annotations

import sys
from time import process_time
import resource
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from panel import BASE, CACHE, H, GROUPS, candle_sources, lexicon, periods, read, save
from run import RESULTS, write
from report import assess, bootstrap
from bridge import Contrast, aggregate, local
from impulse import calibrate, encode_scalar, estimate, scores, source
from memory.daily import replay
from memory.feedback import baseline

METHODS = ("Count", "Net", "Equal", "W_hub", "B_hub", "B_noZ")
TEACHER = ("0_weight", "0_bias", "3_weight", "3_bias", "6_weight", "6_bias", "center", "factor")


def baselines(group, a):
    """Settlement-only correction uses different information from original zero-label transfer."""
    t, x = a["t"], a["X"]
    y = np.where(a["valid"], a["y"], np.nan)
    daily = replay(t, x, y)[1]
    adjusted = baseline(t, np.nan_to_num(daily), np.nan_to_num(y), half=72)
    out = {"X": x, "Quick": np.where(a["valid"], adjusted, np.nan)}
    if group == "early":
        return out
    path = CACHE / "lab_memory" / ("transfer" if group == "cohort" else "") / "predictions.npz"
    if path.exists():
        with np.load(path) as z:
            for left, right in [("assets", "assets"), ("t", "t"), ("raw", "X")]:
                if not np.array_equal(z[left], a[right], equal_nan=left == "raw"):
                    raise ValueError((group, "memory", left))
            if not np.allclose(z["quick"], out["Quick"], rtol=0, atol=1e-10, equal_nan=True):
                raise ValueError("wrong feedback stream")
            out["Q"] = z["local"]
    return out


def primary_delta(a, k):
    f = a["fold"]
    return np.clip(
        a["rate"][f, None] * (a[k + "_contribution"][:, None] - a[k + "_discount"]), -1.25, 1.25
    )


def sender(name, key, v, u, profile, fit):
    """Return one code for the entire hour plus local lookup and the exact pre-compression mean."""
    n = len(BASE)
    before = fit["scores"]
    after = scores(u, key, profile, fit)[H:]
    price = 0
    if name in ("Count", "Net"):
        # Net's 0=negative 1=non-negative, Count's 1=negative.
        lookup = fit["beta"][0] * np.arange(n + 1) / n - fit["level"]
        ids = source(u, key, profile)[H:, :, 0].astype("u1")
        assert np.array_equal(ids, np.unpackbits(np.packbits(ids, axis=1), axis=1))
        frame = ids.sum(1).astype("u1")
        if name == "Net":
            lookup = lookup[::-1]
            frame = n - frame
        if not np.allclose(lookup[frame], after.mean(1), atol=1e-12, rtol=0):
            raise ArithmeticError("count")
    elif name == "Equal":
        lookup = fit["beta"][0] * np.arange(32) - fit["level"]
        codes = source(u, key, profile)[H:, :, 0]
        frame = np.floor(codes.mean(1) + 0.5).astype("u1")
    else:
        if name == "W_hub":
            price = profile.nbytes + 32 * 8
        else:
            centers = calibrate(before)
            before = centers[encode_scalar(before, centers)]
            after = centers[encode_scalar(after, centers)]
            price = centers.nbytes + fit["beta"].nbytes + 8
        # Cross-sectional codebook trained on 15 other markets each time.
        lookup = calibrate(aggregate(before[..., None], True).ravel())
        frame = encode_scalar(after.mean(1), lookup)
    return frame, lookup, after.mean(1), price


def month(group, m, a, i):
    v, u, d = [read(group, m, k) for k in ("fit", "send", "receiver")]
    for k, pool in [("fit", v), ("send", u)]:
        pool["plain"] = candle_sources(group, m, k)["plain"]
    f = a["fold"] == i
    if not np.array_equal(d["t"], a["t"][f]) or not np.array_equal(d["assets"], a["assets"]):
        raise ArithmeticError("hub alignment")
    if not np.array_equal(v["t"][-1] + 7200, d["t"][0]):
        raise ArithmeticError("unmatured fit")
    receiver = {k: d[k] for k in ("p", "t", "x", "z", "market")}
    lex = lexicon(group, m).d
    cost_z = sum(lex[tag].nbytes for tag in TEACHER)
    records = {}
    wires = {}
    prices = []
    keys = ("declining", "fixed1", "fixed5", "wmean", "body", "body")
    for name, key in zip(METHODS, keys):
        kind = "x" if name == "B_noZ" else "full"
        if name in ("Count", "B_noZ"):
            model = Contrast(v, receiver, kind=kind)
            rate = np.pi / (np.sqrt(3) * model.e.std())
            inputs = local(v, kind)
            x = local(receiver, kind)
            mu = inputs.mean(0)
            sd = inputs.std(0).clip(0.015)
            if not np.allclose(np.clip((x - mu) / sd, -4, 4), model.future[:, 1:]):
                raise ArithmeticError("normalizer")
        fit = estimate(model, v, key, lex["book"])
        msg, table, real, cost = sender(name, key, v, u, lex["book"], fit)
        # A real receiver only needs these 0..31 integers, the update, and its own observed inputs.
        if len(table) > 32 or msg.max() >= len(table):
            raise ArithmeticError("wire width")
        coef = fit["local"]
        local_score = (coef[0] + np.clip((x - mu) / sd, -4, 4) @ coef[1:]).reshape(model.shape)
        records[name] = np.clip(rate * (table[msg, None] - local_score), -1.25, 1.25)
        if name in ("B_hub", "W_hub"):
            raw = primary_delta(a, "b" if name == "B_hub" else "w")[f]
            if not np.allclose(
                raw, np.clip(rate * (real[:, None] - local_score), -1.25, 1.25), atol=1e-12, rtol=0
            ):
                raise ArithmeticError("different main algorithm")
        wires[name] = dict(code=msg, table=table, coeff=coef, center=mu, scale=sd, rate=rate)
        params = sum(
            np.asarray(item).nbytes for label, item in wires[name].items() if label != "code"
        )
        prices.append(
            dict(
                month=m,
                model=name,
                origins=len(msg),
                sender_payload_B=len(msg) * (2 if name in ("Count", "Net") else 10),
                sender_table_B=cost,
                sender_z_B=cost_z if name == "W_hub" else 0,
                broadcast_u8_B=msg.nbytes,
                broadcast_packed_B=(5 * len(msg) + 7) // 8,
                local_update_B=params,
                local_z_B=0 if kind == "x" else cost_z,
            )
        )
    return records, wires, prices


def evaluate(group, a, delta, refs):
    pred = {}
    y = a["y"]
    n = a["valid"]
    series = {"n": n.sum(1)}
    for ref, start in refs.items():
        pred[ref] = start
        x = logit(start.clip(1e-6, 1 - 1e-6))
        for name, offset in delta.items():
            pred[ref + "+" + name] = expit(x + offset)
    for k, p in pred.items():
        if not np.array_equal(n, np.isfinite(p)):
            raise ArithmeticError("disappearing predictions")
        series[k] = np.nansum(np.square(p - y), axis=1)
    current = {k: x.sum() for k, x in series.items()}
    draw = bootstrap(a["t"], a["fold"], series, 168)
    rows = []
    for ref, start in refs.items():
        for label in delta:
            k = ref + "+" + label
            p = pred[k]
            row = dict(
                group=group,
                start=ref,
                model=label,
                n=current["n"],
                brier=current[k] / current["n"],
                brier_start=current[ref] / current["n"],
                **assess(current, draw, k, ref),
            )
            for extra in ("B5", "Equal"):
                out = assess(current, draw, k, ref + "+" + extra)
                row.update(
                    {extra + "_" + metric: out[metric] for metric in ("gain", "low", "high")}
                )
            for threshold in (10, 20):
                changed = (p >= threshold / 100).astype(int) - (start >= threshold / 100)
                row[f"tp_diff_{threshold}"] = (changed * y).sum()
                row[f"fp_diff_{threshold}"] = (changed * ~y).sum()
            rows.append(row)
    return rows


def run(group):
    folder = RESULTS / group
    with np.load(folder / "hourly.npz") as z:
        a = {
            k: z[k]
            for k in (
                "t",
                "assets",
                "fold",
                "valid",
                "y",
                "X",
                "rate",
                "w_contribution",
                "w_discount",
                "b_contribution",
                "b_discount",
            )
        }
    before = process_time()
    refs = baselines(group, a)
    bank = []
    records = []
    prices = []
    for i, m in enumerate(periods(group)):
        corrections, wires, costs = month(group, m, a, i)
        bank.append(corrections)
        prices += costs
        records.append(wires)
        print(
            group,
            m,
            round(process_time() - before, 1),
            "s",
            resource.getrusage(0).ru_maxrss,
            "KiB",
            flush=True,
        )
    delta = {k: np.concatenate([x[k] for x in bank]) for k in METHODS}
    for name, tag in (("W", "w"), ("B5", "b")):
        delta[name] = primary_delta(a, tag)
    rows = evaluate(group, a, delta, refs)
    write(folder / "hub.csv", rows)
    write(folder / "pricing.csv", prices)
    fields = {}
    for name in METHODS:
        for k in records[0][name]:
            vals = [r[name][k] for r in records]
            fields[name + "__" + k] = np.concatenate(vals) if k == "code" else np.stack(vals)
    save(folder / "hub.npz", t=a["t"], fold=a["fold"], **fields)
    for row in rows:
        print(
            group,
            row["start"],
            row["model"],
            *[round(row[k], 3) for k in ("gain", "low", "high")],
            flush=True,
        )


if __name__ == "__main__":
    with threadpool_limits(1):
        for g in sys.argv[1:] or GROUPS:
            run(g)
