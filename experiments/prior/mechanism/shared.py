"""Replay a selective 75:25 second opinion with a single online calibrator fitted on X."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import sys

sys.dont_write_bytecode = True
from decisions import HERE, PRICE, SCALE, THRESHOLD, audit, difference, pack, policy
import numpy as np
from scipy.special import expit
from calibration.online import DAY, HALF, LAG, PIVOT, apply, fit_day, replay
from proof.read import Calendar, holm, load


def bank(clock, x, target):
    """Today's map uses only first opinions and matured outcomes up to UTC midnight."""
    source = clock + LAG
    coeff = np.zeros((2, len(clock)))
    offset = np.zeros_like(x)
    updated = np.zeros(len(clock), bool)
    for day in np.unique(clock // DAY) * DAY:
        left, right = np.searchsorted(clock, [day, day + DAY])
        lo = np.searchsorted(source, day - 4 * HALF * DAY)
        hi = np.searchsorted(source, day, side="right")
        if not np.any(np.isfinite(target[lo:hi])):
            continue
        assert hi <= left and source[hi - 1] <= day
        c, extra = fit_day(x[lo:hi], target[lo:hi], day - source[lo:hi])
        coeff[:, left:right] = c[:, None]
        offset[left:right] = extra
        updated[left:right] = True
    return coeff, offset, updated


def routing(meta, z, pending):
    n = meta["n"]

    def column(k):
        return np.r_[z[k].astype(float), [r[k] for r in pending]]

    time = column("t").astype("i8")
    asset = column("asset").astype("i8")
    t, row = np.unique(time, return_inverse=True)
    m = len(meta["assets"])
    assert len(np.unique(row * m + asset)) == len(asset)

    def panel(f):
        v = np.full((len(t), m), np.nan)
        v[row, asset] = f
        return v

    p = column("p__raw")
    y = z["y"] > 1
    target = panel(np.r_[y.astype(float), np.full(len(pending), np.nan)])
    coef, offset, ready = bank(t, panel(p), target)
    a, b = coef[:, row]
    d = offset[row, asset]
    updated = ready[row]

    def g(s, index):
        # Before the first update replay() uses identity, without clipping.
        curved = apply(s, (a[index], b[index]), d[index])
        return np.where(updated[index], curved, s)

    all_rows = slice(None)
    gx = g(p, all_rows)
    theta = expit(PIVOT - (a + d) / (1.0 + b))
    assert np.min(1 + b) > 0.09999 and theta.min() > 1e-6 and theta.max() < 1 - 1e-6
    old = gx >= THRESHOLD
    np.testing.assert_array_equal(old, p >= theta)
    low, high = p < theta / 2, p >= 4 * theta / 3
    ask = ~(low | high)
    strict = (p >= np.maximum(0, (4 * theta - 1) / 3)) & ~high

    # No second opinion enters bank(), the thresholds, or the request mask.
    selected = {}
    for key in ("word", "ratio", "base"):
        called = column("p__" + key)[ask]
        prob = gx.copy()
        prob[ask] = g(0.75 * p[ask] + 0.25 * called, ask)
        selected[key] = prob

    # Full access is used only for scoring counterfactuals.
    q = column("p__word")
    assert p.min() >= 0 and p.max() <= 1 and q.min() >= 0 and q.max() <= 1
    mixture = 0.75 * p + 0.25 * q
    gm = g(mixture, all_rows)
    independent = replay(t, panel(mixture), target)[1][row, asset]
    full = gm >= THRESHOLD
    final = selected["word"] >= THRESHOLD
    np.testing.assert_array_equal(gm[ask], selected["word"][ask])
    np.testing.assert_array_equal(full, mixture >= theta)
    np.testing.assert_array_equal(full[~strict], old[~strict])
    np.testing.assert_array_equal(final, np.where(ask, full, old))

    probs = dict(
        p=p,
        q=q,
        theta=theta,
        gx=gx,
        gm=gm,
        independent=independent,
        ratio=selected["ratio"],
        base=selected["base"],
    )
    flags = dict(
        ask=ask,
        old=old,
        full=full,
        final=final,
        raw=p >= THRESHOLD,
        uncalibrated=mixture >= THRESHOLD,
        strict=strict,
    )

    def rates(mask, stop):
        hours, count = np.unique(time[:stop][mask[:stop]], return_counts=True)
        return dict(
            calls=int(count.sum()),
            fraction=float(count.sum() / stop),
            batches=len(hours),
            peak=int(count.max(initial=0)),
        )

    def trace(stop):
        changed = (full != old)[:stop]
        kept = int((changed & (full == final)[:stop]).sum())
        lost = changed & (full != final)[:stop]
        return dict(
            origins=stop,
            hours=len(np.unique(time[:stop])),
            normal=rates(ask, stop),
            strict=rates(strict, stop),
            full_changes=int(changed.sum()),
            kept=kept,
            retention=kept / int(changed.sum()) if changed.any() else None,
            lost_low=int((lost & low[:stop]).sum()),
            lost_high=int((lost & high[:stop]).sum()),
            lost_called=int((lost & ask[:stop]).sum()),
            new_changes=int((~changed & (old != final)[:stop]).sum()),
        )

    def detail(j):
        return dict(
            index=int(j) if j < n else None,
            t=int(time[j]),
            asset=int(asset[j]),
            symbol=meta["assets"][asset[j]],
            event=int(y[j]) if j < n else None,
            high=int(column_previous[j] > 1),
            y=float(z["y"][j]) if j < n else None,
            **{k: float(v[j]) for k, v in probs.items()},
            **{k: int(v[j]) for k, v in flags.items()},
        )

    column_previous = column("previous")
    examples = {}
    for key, condition in (("added", ~old & final), ("cancelled", old & ~final)):
        for suffix, result in (("_event", y), ("_quiet", ~y)):
            indices = np.flatnonzero(condition[:n] & result)
            if len(indices):
                examples[key + suffix] = detail(indices[0])
    lower = np.flatnonzero(low[:n])
    if len(lower):
        examples["closest_skipped"] = detail(lower[np.argmin(np.abs(gm[lower] - THRESHOLD))])
    missed = np.flatnonzero((full != final)[:n])
    if len(missed):
        examples["first_lost"] = detail(missed[0])
    details = dict(
        settled=trace(n),
        issued=trace(len(p)),
        theta_range=[float(theta.min()), float(theta.max())],
        pending=[detail(i) for i in range(n, len(p))],
        examples=examples,
    )
    models = dict(
        gx=gx[:n], gm=gm[:n], independent=independent[:n], **{k: v[:n] for k, v in selected.items()}
    )
    return models, details, probs, flags


def evaluate(meta, z, models):
    y = z["y"] > 1
    clock = Calendar(meta, z, 168)
    scores = {k: policy(v, y) for k, v in models.items()}
    against = {}
    family = ("gx", "independent", "ratio", "base")
    word = models["word"]
    for k in (*family, "gm"):
        ref = models[k]
        entry = difference(clock, y, word, ref)
        loss = clock.paired((word - y) ** 2, (ref - y) ** 2)
        entry.update(brier_gain=loss["percent"], brier_ci=loss["blocks"]["168"]["percent"])
        against[k] = entry
    for k, p in zip(family, holm([against[k]["p"] for k in family])):
        against[k]["holm"] = p
    return dict(events=int(y.sum()), models=scores, against=against)


def columns(z, probs, flags):
    n = len(z["t"])
    rows = dict(
        t=z["t"],
        asset=z["asset"],
        event=(z["y"] > 1).astype("u1"),
        high=(z["previous"] > 1).astype("u1"),
    )
    cut = np.arange(1, SCALE + 1) / SCALE
    for k, x in probs.items():
        rows[k] = np.searchsorted(cut, x[:n], side="right").astype("<u2")
        np.testing.assert_array_equal(rows[k] >= 2000, x[:n] >= THRESHOLD)
    for k, v in flags.items():
        rows[k] = v[:n].astype("u1")
    return rows


def run(group, check):
    meta, z = load(group)
    pending = HERE.parents[2] / "site/data/pending.js"
    extension = (
        json.loads(pending.read_text(encoding="utf8").strip().split("=", 1)[1].rstrip(";"))
        if pending.is_file()
        else {}
    )
    known = group in extension
    models, details, probs, flags = routing(meta, z, extension.get(group, []))
    issued = details["issued"]
    passed = (
        (issued["normal"]["fraction"] <= 0.125 and (issued["retention"] or 0) >= 0.95)
        if known
        else None
    )
    doc = dict(
        **meta,
        threshold=THRESHOLD,
        avoidable=PRICE,
        scale=SCALE,
        complete_pending=known,
        passed=passed,
        **details,
        **evaluate(meta, z, models),
    )
    print("issued", issued, "complete", known, "engineering criteria", passed)
    print("settled", details["settled"])
    for k, r in doc["against"].items():
        print(
            "vs",
            k,
            "hits",
            r["net_hits"],
            "checks",
            r["extra_checks"],
            "saved",
            r["saved"],
            "CI",
            np.round(r["ci_total"], 2),
            "Holm",
            r.get("holm"),
            "Brier %",
            round(r["brier_gain"], 4),
            np.round(r["brier_ci"], 4),
        )
    rows = columns(z, probs, flags)
    summary = HERE / f"shared-{group}.json"
    js = HERE / f"shared-{group}.js"
    prefix = f'globalThis.QData["shared/{group}"]='
    if check:
        audit(json.loads(summary.read_text(encoding="utf8")), doc)
        text = js.read_text(encoding="utf8").strip()
        if not (text.startswith(prefix) and text.endswith(";")):
            raise ValueError("web export")
        web = json.loads(text[len(prefix) : -1])
        saved = web.pop("columns")
        audit(web, doc)
        assert set(saved) == set(rows)
        for k, col in saved.items():
            raw = gzip.decompress(base64.b64decode(col["bytes"], validate=True))
            np.testing.assert_array_equal(
                np.frombuffer(raw, np.dtype(col["dtype"]).newbyteorder("<")), rows[k]
            )
        print("matched summary and all web columns")
        return
    summary.write_text(json.dumps(doc, indent=1, allow_nan=False) + "\n", encoding="utf8")
    encoded = dict(**doc, columns={k: pack(v) for k, v in rows.items()})
    js.write_text(
        prefix + json.dumps(encoded, separators=(",", ":"), allow_nan=False) + ";\n",
        encoding="utf8",
    )
    print(js.name, js.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["transfer", "prior"])
    parser.add_argument(
        "--check", action="store_true", help="compare with saved results without writing"
    )
    options = parser.parse_args()
    run(options.group, options.check)
