"""Read-only rolling fits. Each output is confined to this folder."""

from __future__ import annotations

import sys
from time import process_time
import csv
import resource
import numpy as np
from threadpoolctl import threadpool_limits

from panel import GROUPS, HERE, read, periods, lexicon, candle_sources, BASE, save
from receive import forecast, PRIMARY_NAMES

RESULTS = HERE / "results"


def write(file, rows):
    file.parent.mkdir(exist_ok=True, parents=True)
    with file.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def metrics(q, valid, y):
    """All methods share exactly the original local-X support."""
    out = {}
    loss = {}
    target = y[valid]
    occurred = y.sum(axis=1)
    active = valid.any(axis=1)
    for k, z in q.items():
        if not np.array_equal(valid, np.isfinite(z)):
            raise ValueError((k, "changed coverage"))
        p = z[valid]
        u = p.clip(1.0e-6, 1.0 - 1.0e-6)
        loss[k] = np.where(valid, np.square(z - y), 0.0)
        residual = (np.nansum(z, axis=1) - occurred)[active]
        cell = np.minimum((p * 10).astype(int), 9)
        stats = dict(
            brier_sum=loss[k].sum(),
            nll_sum=-np.where(target, np.log(u), np.log1p(-u)).sum(),
            predicted=p.sum(),
            abs_count=np.abs(residual).sum(),
            sq_count=(residual**2).sum(),
        )
        stats.update(
            {
                f"bin{i}": v
                for i, v in enumerate(np.bincount(cell, weights=target - p, minlength=10))
            }
        )
        for cut in (10, 20):
            alert = p >= cut / 100
            original = q["X"][valid] >= cut / 100
            stats.update(
                {
                    f"{cut}_{name}": int(a.sum())
                    for name, a in (
                        ("tp", target & alert),
                        ("fp", ~target & alert),
                        ("fn", target & ~alert),
                        ("caught", target & alert & ~original),
                        ("missed", target & ~alert & original),
                    )
                }
            )
        out[k] = stats
    return out, loss


def summarize(group, records):
    t = np.concatenate([row["t"] for row in records])
    keys = tuple(records[0]["stats"])
    a = records[0]["assets"]
    counts = np.stack([r["valid"].sum(0) for r in records])
    order = [r["month"] for r in records]
    if any(not np.array_equal(r["assets"], a) or tuple(r["stats"]) != keys for r in records):
        raise ValueError("changing grid")
    n = counts.sum()
    hours = sum(r["valid"].any(1).sum() for r in records)
    events = sum(r["y"].sum() for r in records)
    per_item = np.stack([r["asset_loss"] for r in records])  # month x model x asset
    summary = []
    by_time = []
    by_market = []
    for i, k in enumerate(keys):
        rows = [r["stats"][k] for r in records]
        stat = {tag: sum(j[tag] for j in rows) for tag in rows[0]}
        ref = per_item[:, 0, :]
        self = per_item[:, i, :]
        gain = 100 * (1 - self.sum() / ref.sum())
        result = dict(
            model=k,
            n=n,
            events=events,
            origins=hours,
            expected=stat["predicted"],
            brier=stat["brier_sum"] / n,
            gain_vs_X=gain,
            nll=stat["nll_sum"] / n,
            ece10=sum(abs(stat[f"bin{b}"]) for b in range(10)) / n,
            mae_count=stat["abs_count"] / hours,
            rmse_count=np.sqrt(stat["sq_count"] / hours),
            win_months=(self.sum(1) < ref.sum(1)).sum(),
            win_assets=(self.sum(0) < ref.sum(0)).sum(),
        )
        result.update({f"{tag}": s for tag, s in stat.items() if tag.startswith(("10_", "20_"))})
        summary.append(result)
        for dim, names, table, field in [(1, order, by_time, "month"), (0, a, by_market, "market")]:
            for name, weight, s, base in zip(names, counts.sum(dim), self.sum(dim), ref.sum(dim)):
                table.append(
                    {
                        field: name,
                        "model": k,
                        "n": weight,
                        "loss": s,
                        "loss_X": base,
                        "gain_vs_X": 100 * (1 - s / base) if base > 0 else "",
                    }
                )
    folder = RESULTS / group
    write(folder / "scores.csv", summary)
    write(folder / "months.csv", by_time)
    write(folder / "markets.csv", by_market)
    explain = []
    for k in records[0]["diagnostics"]:
        raw = [r["diagnostics"][k] for r in records]
        s = {tag: sum(j[tag] for j in raw) for tag in raw[0]}
        r2 = {
            tag[:-4] + "_r2": 1 - s[tag[:-4] + "_sse"] / v
            for tag, v in s.items()
            if tag.endswith("_sst")
        }
        explain.append({"model": k, **r2, **s})
    write(folder / "content.csv", explain)
    # Raw verification arrays. 16 × 5-bit frames with scalar lookup tables and the recipient offsets.
    arrays = {
        k: np.concatenate([r[k] for r in records])
        for k in ("valid", "y", "hourly_loss", *PRIMARY_NAMES)
    }
    for key in (
        "decliners",
        "decliners_fp",
        "w_frame",
        "w_contribution",
        "w_discount",
        "b_frame",
        "b_contribution",
        "b_discount",
    ):
        arrays[key] = np.concatenate([r["audit"][key] for r in records])
    arrays["rate"] = np.array([r["audit"]["rate"] for r in records])
    for key in records[0]["weights"]:
        arrays[key] = np.stack([r["weights"][key] for r in records])
    path = folder / "hourly.npz"
    save(
        path,
        t=t,
        assets=a,
        senders=np.asarray(BASE),
        models=np.asarray(keys),
        months=np.asarray(order),
        asset_loss=per_item,
        fold=np.repeat(np.arange(len(order), dtype="u1"), [len(r["t"]) for r in records]),
        **arrays,
    )
    if group == "client" and (HERE / "pressure_dev.csv").exists():
        with (HERE / "pressure_dev.csv").open() as f:
            ref = {r["key"]: float(r["base"]) for r in csv.DictReader(f)}
        previous = {
            "W": "wmean",
            "B5": "body5",
            "D5": "fixed5",
            "K5": "minute5",
            "BW5": "body+wmean5",
            "Xpeer5": "x5",
        }
        for r in summary:
            if r["model"] in previous and abs(ref[previous[r["model"]]] - r["gain_vs_X"]) > 1.0e-9:
                raise ArithmeticError(("development replay", r["model"], r["gain_vs_X"]))
    for r in summary:
        if r["model"] in PRIMARY_NAMES + ("W_diff", "B5_stale", "Xpeer5", "B", "D1"):
            print(
                group,
                r["model"],
                n,
                round(r["gain_vs_X"], 4),
                r["win_months"],
                r["win_assets"],
                flush=True,
            )
    print("saved", path, "MB", round(path.stat().st_size / 1e6, 1), flush=True)


def month(group, m):
    fit, send, obs = [read(group, m, k) for k in ("fit", "send", "receiver")]
    fit.update(candle_sources(group, m, "fit"))
    send.update(candle_sources(group, m, "send"))
    visible = {k: obs[k] for k in ("t", "market", "p", "x", "z")}
    q, audit, weights, diagnostics = forecast(fit, send, visible, lexicon(group, m).d["book"])
    valid, y = obs["valid"], obs["y"] == 1
    stats, loss = metrics(q, valid, y)
    return dict(
        t=obs["t"],
        valid=valid,
        y=y,
        month=m,
        assets=obs["assets"],
        stats=stats,
        audit=audit,
        weights=weights,
        diagnostics=diagnostics,
        hourly_loss=np.column_stack([x.sum(1) for x in loss.values()]),
        asset_loss=np.stack([x.sum(0) for x in loss.values()]),
        **{k: q[k] for k in PRIMARY_NAMES},
    )


def run(group):
    if group not in GROUPS:
        raise ValueError(group)
    records = []
    for m in periods(group):
        tick = process_time()
        records.append(month(group, m))
        print(
            group,
            m,
            round(process_time() - tick, 2),
            "s",
            resource.getrusage(0).ru_maxrss,
            "KiB",
            flush=True,
        )
    summarize(group, records)


if __name__ == "__main__":
    with threadpool_limits(1):
        for group in sys.argv[1:] or GROUPS:
            run(group)
