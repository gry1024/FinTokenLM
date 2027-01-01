"""Recompute paired scores from records.npz. No weights or price archives needed."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
import numpy as np
from study.stats import paired, holm, write

MAIN = (("mix", "X"), ("mix", "no_word"), ("mix", "shape"), ("mix", "soft"))
MORE = (
    ("T", "T0"),
    ("T", "X"),
    ("XW", "X"),
    ("X", "K"),
    ("X", "T0"),
    ("half", "X"),
    ("half", "mix"),
    ("mix", "candle"),
    ("mix", "concat"),
    ("two_T", "two_X"),
)
UNIT = (("mix", "X"), ("mix", "no_word"), ("T", "T0"))


def read(data, scheme):
    venue = "binance" if scheme == "binance" else "bybit"
    y = (data[venue + "_rv"] > data["gate"]).astype("d")
    active = data[venue + "_active"] / 240.0
    seed = {
        k.split("_")[1]: v.astype("d")
        for k, v in data.items()
        if k.startswith(scheme + "_") and v.ndim == 3
    }
    q = {name: p.mean(0) for name, p in seed.items()}
    x = q["X"]
    for key, branch in (
        ("mix", "T"),
        ("no_word", "T0"),
        ("shape", "S"),
        ("soft", "Z"),
        ("candle", "K"),
        ("concat", "XW"),
    ):
        if branch in q:
            q[key] = 0.75 * x + 0.25 * q[branch]
    q["half"] = 0.5 * x + 0.5 * q["T"]
    loss = {k: (v - y) ** 2 for k, v in q.items()}
    # Equal forward budgets. Each fold first computes an actual score, then
    # scores are averaged (not the forecasts) before the block resampling.
    two = (seed["X"].sum(0) - seed["X"]) / 2
    for name in ("X", "T"):
        values = 0.75 * two + 0.25 * seed[name]
        loss["two_" + name] = np.square(values - y).mean(0)
    return y, active, q, loss


def moves(p, base, y):
    a, b = p >= 0.20, base >= 0.20
    plus = a & ~b
    less = b & ~a
    return dict(
        extra=int(plus.sum()),
        extra_event=int(y[plus].sum()),
        removed=int(less.sum()),
        removed_event=int(y[less].sum()),
    )


def day_diagnostics(t, loss, baseline):
    day = t // 86400
    diff = baseline - loss
    values = np.asarray([diff[day == d].sum() for d in np.unique(day)])
    n = np.array([(day == d).sum() * diff.shape[1] for d in np.unique(day)])
    drop = (diff.sum() - values) / (diff.size - n)
    return dict(
        positive_days=int((values > 0).sum()),
        days=len(n),
        drop_day=[drop.min(), drop.max()],
        weeks=[diff[i : i + 168].mean() for i in range(0, len(t), 168)],
    )


def pair(a, b, t):
    summary = paired(a, b, t, blocks=(24, 168))
    return dict(
        n=summary["n"],
        d=summary["absolute"],
        pct=summary["percent"],
        ci=summary["blocks"]["168"]["absolute"],
        ci_pct=summary["blocks"]["168"]["percent"],
        p=summary["blocks"]["168"]["p"],
        daily=summary["blocks"]["24"]["absolute"],
        wins=summary["wins"],
        drop_asset_pct=summary["loo"],
    )


def analyse(z, scheme, days, assets):
    y, active, q, loss = read(z, scheme)
    t = z["t"]
    pairs = MAIN + MORE if scheme in ("binance", "bybit") else UNIT
    row = dict(n=y.size, events=int(y.sum()), mean=float(y.mean()), scores={}, pairs={}, splits={})
    for name, p in q.items():
        on = p >= 0.2
        row["scores"][name] = dict(
            brier=loss[name].mean(),
            squared_mean_bias=(p - y).mean() ** 2,
            squared_market_bias=np.square((p - y).mean(axis=0)).mean(),
            within_market_variance=(p - y).var(axis=0).mean(),
            forecast=p.mean(),
            calls=int(on.sum()),
            events_called=int(y[on].sum()),
        )
    for name in ("two_T", "two_X"):
        row["scores"][name] = dict(brier=loss[name].mean())
    for first, ref in pairs:
        a, b = loss[first], loss[ref]
        key = first + "|" + ref
        details = row["pairs"][key] = pair(a, b, t)
        details.update(day_diagnostics(t, a, b))
        if first in q:
            details["changes"] = moves(q[first], q[ref], y)
    displacement = q["T"] - q["X"]
    row["origin"] = dict(
        alignment=(0.5 * (y - q["X"]) * displacement).mean(),
        dispersion=(0.0625 * displacement**2).mean(),
    )
    if scheme in ("binance", "bybit"):
        tests = [row["pairs"][f"{a}|{b}"] for a, b in MAIN]
        for s, p in zip(tests, holm([a["p"] for a in tests])):
            s["holm"] = float(p)
        for tag, mask in [
            ("sparse", active < 0.25),
            ("dense", active >= 0.25),
            ("drop_first", np.broadcast_to(t[:, None] > t[0], y.shape)),
        ]:
            tmp = row["splits"][tag] = dict(n=int(mask.sum()), events=int(y[mask].sum()), pairs={})
            for a, b in MAIN[:2]:
                tmp["pairs"][a + "|" + b] = pair(
                    np.where(mask, loss[a], np.nan), np.where(mask, loss[b], np.nan), t
                )
        for d in np.unique(t // 86400):
            valid = t // 86400 == d
            item = slice_data(scheme, str(np.datetime64(int(d), "D")), valid, y, active, loss)
            days.append(item)
        for j, s in enumerate(z["symbols"]):
            item = slice_data(scheme, s, (slice(None), j), y, active, loss)
            assets.append(item)
    return row


def slice_data(scheme, index, ix, y, active, loss):
    fields = dict(
        venue=scheme, index=index, n=y[ix].size, events=int(y[ix].sum()), active=active[ix].mean()
    )
    for k, a in loss.items():
        fields[k] = float(a[ix].mean())
    for _, base in MAIN:
        fields["gain_over_" + base] = fields[base] - fields["mix"]
    return fields


def grouped(d):
    # Test a between-venue contrast using one paired timestamp/asset draw.
    datasets = [read(d, venue) for venue in ("bybit", "binance")]
    out = {}
    for a, b in MAIN:
        ga, gb = [v[-1][b] - v[-1][a] for v in datasets]
        z = paired(gb, ga, d["t"], blocks=(24, 168))
        out[a + "|" + b] = dict(
            change=z["absolute"],
            ci=z["blocks"]["168"]["absolute"],
            daily=z["blocks"]["24"]["absolute"],
        )
    return out


def rescale(z):
    """Post-hoc decomposition of the two fixed input normalization checks."""
    y, _, original, base = read(z, "bybit")

    def attribution(x, arm, ref):
        test = 0.75 * x + 0.25 * arm["T"]
        control = x if ref == "X" else 0.75 * x + 0.25 * arm["T0"]
        return (control - y) ** 2 - (test - y) ** 2

    def signed(shift):
        p = paired(np.zeros_like(shift), shift, z["t"], blocks=(24, 168))
        return dict(
            change=p["absolute"],
            ci=p["blocks"]["168"]["absolute"],
            daily=p["blocks"]["24"]["absolute"],
        )

    out = {}
    for scheme in ("activity", "local"):
        _, _, revised, alt = read(z, scheme)
        rows = out[scheme] = {
            key: pair(alt[key], base[key], z["t"]) for key in ("X", "mix")
        }
        rows["X_vs_original_mix"] = pair(alt["X"], base["mix"], z["t"])
        # Brier gains can have either sign. Do not divide one by the other.
        for ref in ("X", "no_word"):
            initial, final = (v[ref] - v["mix"] for v in (base, alt))
            rows["gain_shift_vs_" + ref] = signed(final - initial)
            # Average the two exact substitution orders. These counterfactual
            # combinations are for attribution only, not additional candidates.
            x_only = attribution(revised["X"], original, ref)
            other_only = attribution(original["X"], revised, ref)
            rows["explain_vs_" + ref] = dict(
                change_X=signed(((x_only - initial) + (final - other_only)) / 2),
                change_T=signed(((other_only - initial) + (final - x_only)) / 2),
                gain_X_changed_only=x_only.mean(),
                gain_T_changed_only=other_only.mean(),
            )
    return out


def overlap(d):
    y, _, q, loss = read(d, "bybit")
    remote, _, _, _ = read(d, "binance")
    out = {}
    for tag, one, two in (
        ("both", 1, 1),
        ("bybit_only", 1, 0),
        ("binance_only", 0, 1),
        ("neither", 0, 0),
    ):
        ix = (y == one) & (remote == two)
        changes = {}
        for model, baseline in MAIN[:2]:
            changes[baseline] = float((loss[baseline][ix] - loss[model][ix]).sum() / y.size)
        out[tag] = dict(n=int(ix.sum()), gain=changes, p=q["mix"][ix].mean(), x=q["X"][ix].mean())
    return out


def main():
    with np.load(HERE / "records.npz") as data:
        z = dict(data)
    days = []
    assets = []
    out = {
        scheme: analyse(z, scheme, days, assets)
        for scheme in ("bybit", "binance", "activity", "local")
    }
    out.update(
        delta=grouped(z),
        rescale=rescale(z),
        overlap=overlap(z),
        symbols=z["symbols"],
        seeds=z["seeds"],
        gate=z["gate"],
        max_x_difference=z["max_x_difference"],
    )
    write(HERE / "scores.json", out)
    for name, data in [("days", days), ("assets", assets)]:
        with (HERE / (name + ".csv")).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for k in ("bybit", "binance", "activity", "local"):
        q = out[k]
        print(k, q["n"], q["events"], q["origin"])
        print({a: round(v["brier"], 7) for a, v in q["scores"].items()})
        for a, v in q["pairs"].items():
            print(
                a,
                round(v["d"] * 1e6),
                np.round(v["ci"] * 1e6),
                round(v["pct"], 3),
                round(v["p"], 4),
                round(v.get("holm", -1), 4),
                v["positive_days"],
                v["wins"],
            )


if __name__ == "__main__":
    main()
