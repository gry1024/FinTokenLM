"""One rolling run per calendar. Reuse the identical 10 bytes locally and across markets."""

from __future__ import annotations

from data import (
    BASE,
    HERE,
    RESULTS,
    periods,
    fit,
    observed,
    source_event,
    heldout_local,
    cross,
    read,
)
import quantizer as codec
from receive import pack, unpack
from engine.market import iso, save
import numpy as np
from threadpoolctl import threadpool_limits
from time import process_time
import csv
import json
import resource
import sys

MAIN = ("none", "W", "D5", "J32", "Grid", "Z")
WHICH = {"modern": ("client", "cohort"), "early": ("early",)}


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def forecast(payload, s):
    return codec.predictions(payload["level"], payload["ids"], payload["pz"], s)


def logrows(group, kind, m, assets, t, q, y):
    valid = np.isfinite(y)
    events = y == 1
    summaries = []
    losses = {}
    for name, p in q.items():
        if p.shape != y.shape or not np.array_equal(valid, np.isfinite(p)):
            raise ValueError(("different coverage", group, m, kind, name))
        e = np.where(valid, (p - y) ** 2, 0.0)
        l = p[valid].clip(1.0e-6, 1.0 - 1.0e-6)
        risks = events[valid]
        loss = -np.where(risks, np.log(l), np.log1p(-l))
        summaries.append(
            dict(
                group=group,
                reader=kind,
                month=m,
                key=name,
                n=int(valid.sum()),
                events=int(events.sum()),
                estimate=np.nansum(p),
                brier_sum=e.sum(),
                nll_sum=loss.sum(),
                tp10=int(((p >= 0.1) & events).sum()),
                fp10=int(((p >= 0.1) & ~events).sum()),
                tp20=int(((p >= 0.2) & events).sum()),
                fp20=int(((p >= 0.2) & ~events).sum()),
            )
        )
        if name in MAIN:
            losses[name] = e
    vals = np.stack([losses[k].sum(1) for k in MAIN], axis=1)
    assetsum = np.stack([losses[k].sum(0) for k in MAIN], axis=0)
    return summaries, dict(
        t=t,
        n=valid.sum(1),
        events=events.sum(1),
        assets=np.array(assets),
        byasset=assetsum,
        nasset=valid.sum(0),
        loss=vals,
    )


def measures(calendar, m, payload, s):
    d = payload["d"]
    mean = s["train_mean"]
    out = []
    for key, code in payload["ids"].items():
        u = s["observed_" + key][code]
        out.append(
            dict(
                calendar=calendar,
                month=m,
                key=key,
                n=len(d),
                used=len(np.unique(code)),
                sse=np.square(d - u).sum(),
                sst=np.square(d - mean).sum(),
                across_sse=np.square((d - u).mean(1)).sum(),
                across_sst=np.square(d.mean(1) - mean).sum(),
            )
        )
    return out


def examples(group, t, source, p, y, symbols, cq, cy, info, s):
    """First simultaneous threshold crossings. Subsequent reporting separates events and misses."""
    rising_src = (p["none"] < 0.2) & (p["J32"] >= 0.2)
    rising_dst = (cq["none"] < 0.2) & (cq["J32"] >= 0.2)
    out = []
    for i in np.flatnonzero(rising_src.any(1) & rising_dst.any(1)):
        first = int(np.flatnonzero(rising_src[i])[0])
        dst = int(np.flatnonzero(rising_dst[i])[0])
        ids = source["ids"]["J32"][i]
        ident = ids[first]

        def record(probs, observed, j):
            return dict(event=bool(observed[i, j]), **{k: float(probs[k][i, j]) for k in MAIN})

        out.append(
            dict(
                group=group,
                utc=iso(t[i]),
                origin=int(t[i]),
                codes=ids.tolist(),
                sender=BASE[first],
                index=first,
                R=int(source["level"][i, first]),
                id=int(ident),
                d=float(source["d"][i, first]),
                reconstructed=float(s["observed_J32"][ident]),
                direction=int(s["direction_J32"][ident]),
                local=record(p, y, first),
                receiver=str(symbols[dst]),
                remote=record(cq, cy, dst),
                broadcast=float(info["correction"][i]),
                discount=float(info["local"][i, dst]),
                rate=float(info["rate"]),
            )
        )
    return out


def month(calendar, m):
    groups = WHICH[calendar]
    version = groups[0]
    s, lex, ctrl = fit(version, m)
    # The direction prototypes are frozen before any subsequent labels are read.
    s["train_mean"] = np.average(s["observed_J32"], weights=s["count_J32"])
    v, train = observed(version, m, s, "fit")
    u, sent = observed(version, m, s, "send")
    if v["t"][-1] + 3900 > u["t"][0]:
        raise ArithmeticError("unsettled fit")
    t = u["t"]
    frame = pack(sent["ids"]["J32"])
    restored = unpack(frame)
    if not np.array_equal(restored, sent["ids"]["J32"]):
        raise ArithmeticError("packing")
    sent["ids"]["J32"] = restored
    p = forecast(sent, s)
    y = source_event(version, m, t)
    rows = {"sender": logrows(calendar, "sender", m, BASE, t, p, y)}
    diagnostics = measures(calendar, m, sent, s)
    cases = []
    for group in groups:
        obs = read(group, m, "receiver")
        if not np.array_equal(t, obs["t"]) or set(BASE) & set(obs["assets"]):
            raise ArithmeticError(("grid", m, group))
        op = heldout_local(
            group, m, {k: z for k, z in obs.items() if k not in ("y", "rv")}, s, lex, ctrl
        )
        q, info = cross(v, train, sent, {k: obs[k] for k in ("x", "z", "t", "p", "market")}, s)
        y2 = obs["y"]
        # Optional check only. No archived probability from this step can enter any learner.
        prior = HERE.parent / "network" / "results" / group / "hourly.npz"
        if prior.exists():
            with np.load(prior) as z:
                sl = np.searchsorted(z["t"], t)
                np.testing.assert_array_equal(z["t"][sl], t)
                np.testing.assert_allclose(q["D5"], z["D5"][sl], atol=1e-11, rtol=0, equal_nan=True)
        for role, alarms in [("local", op), ("cross", q)]:
            rows[group + "_" + role] = logrows(group, role, m, obs["assets"], t, alarms, y2)
        cases.extend(examples(group, t, sent, p, y, obs["assets"], q, y2, info, s))
    selected = {
        k: z
        for k, z in s.items()
        if k.startswith("cross_")
        or k.endswith("J32")
        or k
        in (
            "amp",
            "center",
            "factor",
            "beta",
            "bias",
            "J32_risk",
            "J32_dir",
            "cuts",
            "vocab_rows",
            "calibration_rows",
        )
    }
    return rows, diagnostics, cases, dict(**selected, t=t, frames=frame, R=sent["level"], actual=y)


def run(calendar):
    target = RESULTS / calendar
    target.mkdir(parents=True, exist_ok=True)
    summaries = []
    diagnostics = []
    records = {}
    cases = []
    for m in periods(WHICH[calendar][0]):
        stamp = process_time()
        streams, probe, eg, wire = month(calendar, m)
        save(target / "wire" / f"{m}.npz", **wire)
        cases.extend(eg)
        diagnostics.extend(probe)
        for role, (summary, data) in streams.items():
            summaries.extend(summary)
            records.setdefault(role, []).append(data)
        print(
            calendar,
            m,
            round(process_time() - stamp, 2),
            "cpu s",
            resource.getrusage(0).ru_maxrss,
            "KiB",
            flush=True,
        )
    write(target / "months.csv", summaries)
    write(target / "direction.csv", diagnostics)
    (target / "cases.json").write_text(
        json.dumps(cases, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    )
    for role, r in records.items():
        if any(not np.array_equal(x["assets"], r[0]["assets"]) for x in r):
            raise ValueError("changing asset order")
        series = {k: np.concatenate([x[k] for x in r]) for k in ("t", "n", "events", "loss")}
        by_asset = np.stack([x["byasset"] for x in r])
        coverage = np.stack([x["nasset"] for x in r])
        save(
            target / (role + ".npz"),
            **series,
            key=np.array(MAIN),
            assets=r[0]["assets"],
            byasset=by_asset,
            coverage=coverage,
        )


if __name__ == "__main__":
    with threadpool_limits(1):
        for calendar in sys.argv[1:] or WHICH:
            run(calendar)
