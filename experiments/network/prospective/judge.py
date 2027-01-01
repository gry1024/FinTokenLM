"""Offline settlement. Never opens the time API or creates an issue receipt."""

from __future__ import annotations
from core import FIELD, LEDGER, PLAN, MODELS, PAIRS, Predictor, encode
from sealed import spec, sealed
from study.record import Observation
from engine.market import iso
import argparse
import csv
import time
import numpy as np
from threadpoolctl import threadpool_limits


def grade(rows, plan):
    summary = {"planned": len(PLAN), "status": plan, "settled": len(rows), "n": 16 * len(rows)}
    if not rows:
        return summary, []
    y = np.stack([r[2] > 1 for r in rows])
    probs = {k: np.array([r[1]["p"][k] for r in rows]) for k in MODELS}
    means = {}
    loss = {}
    for name, p in probs.items():
        if p.shape != y.shape or not np.all((p >= 0) & (p <= 1)):
            raise ValueError(name)
        error = np.square(p - y)
        loss[name] = error.sum(1)
        score = dict(
            brier=float(error.mean()),
            expected=float(p.sum()),
            count_mae=float(abs(p.sum(1) - y.sum(1)).mean()),
        )
        for level in (10, 20):
            fire = p >= level / 100
            score[str(level)] = dict(
                tp=int((fire & y).sum()), fp=int((fire & ~y).sum()), fn=int((~fire & y).sum())
            )
        means[name] = score
    contrasts = []
    for model, ref in (
        *PAIRS,
        ("B5", "B"),
        ("B_hub", "B5"),
        ("Equal", "Count"),
        ("B5", "B_silence"),
    ):
        total = float(loss[ref].sum())
        d = loss[ref] - loss[model]
        contrasts.append(
            dict(
                model=model,
                ref=ref,
                primary=(model, ref) in PAIRS,
                saved_per_market=float(d.sum() / y.size),
                gain_pct=float(100 * d.sum() / total) if total > 0 else None,
                hours_better=int((d > 0).sum()),
                hours_worse=int((d < 0).sum()),
            )
        )
    summary.update(events=int(y.sum()), scores=means, comparisons=contrasts)
    table = []
    for t, r, ratios in rows:
        for j, s in enumerate(r["assets"]):
            table.append(
                dict(
                    origin=t,
                    utc=iso(t),
                    symbol=s,
                    rv_over_gate=float(ratios[j]),
                    event=int(ratios[j] > 1),
                    **{k: r["p"][k][j] for k in MODELS},
                )
            )
    return summary, table


def score(replay):
    s = spec()
    end, issued = sealed(s, Predictor() if replay else None)
    obs = Observation(FIELD / "pair")
    if obs.names != s["assets"]:
        raise ValueError("different receiver order")
    plans = []
    rows = []
    for t in PLAN:
        row = dict(origin=t, utc=iso(t))
        if t not in issued:
            if (LEDGER / "pred" / f"{t}.json").exists():
                row["status"] = "unsealed"
            else:
                row["status"] = "missing" if time.time() >= t + 300 else "open"
        else:
            c, pred = issued[t]
            row["issued_ms"] = c["issued_ms"]
            if not c["valid"]:
                row["status"] = "late"
            elif t not in obs.actual:
                row["status"] = "pending"
            else:
                actual = obs.actual[t]
                if (
                    actual["receipt"] != pred["parents"]["pair"]
                    or actual["origin"] != t
                    or actual["start"] != t + 300
                    or actual["end"] != t + 3900
                    or actual["asof_ms"] < (t + 3900) * 1000
                ):
                    raise ValueError("unmatched maturity")
                # Reconstruct all 240 log returns and compare each RV to the source settlement.
                y = obs.realized(t)["y"]
                if [s for s, hit in zip(obs.names, y > 1.0) if hit] != actual["above"]:
                    raise ValueError("inconsistent breach list")
                row.update(status="settled", asof_ms=actual["asof_ms"], events=int((y > 1).sum()))
                rows.append((t, pred, y))
        plans.append(row)
    summary, table = grade(rows, plans)
    summary["last_receipt_sha"] = end
    return summary, table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="re-evaluate forecasts strictly from their recorded prefixes",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="update derived ledger/score.json and ledger/markets.csv",
    )
    opts = parser.parse_args()
    with threadpool_limits(1):
        result, rows = score(opts.replay)
    print(
        "settled",
        result["settled"],
        "of",
        result["planned"],
        "hours,",
        result["n"],
        "market-hours,",
        result.get("events", 0),
        "events",
    )
    for comparison in result.get("comparisons", []):
        print(comparison)
    if opts.save:
        (LEDGER / "score.json").write_bytes(encode(result))
        if rows:
            with (LEDGER / "markets.csv").open("w", encoding="utf8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
