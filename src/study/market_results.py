"""Blind and monthly tables for local forecasts, word-based updates and messages.
Reporting only. No model fitting or model choice is done on these panels.
"""

from __future__ import annotations
from pathlib import Path
import sys, argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import CACHE, GATE
from exp.window import PERIODS
from study.stats import paired, prob_scores, holm, write, operative, top, calibration, decisive
from study.decisions import strategy, decisions

SOURCE = CACHE / "evaluation"
DIRECT = [
    "word",
    "trade",
    "candle",
    "har",
    "simple",
    "ols_level",
    "ols_minute",
    "ols_loghar",
    "ols_loghar_count",
]
ERROR = ["error_mix", "error_control", "error_words", "error_soft", "error_direct", "error_global"]
REVISION = [
    "revision",
    "unbinned",
    "revision_plain",
    "revision_event",
    "revision_sham",
    "revision_shape",
]
MESSAGE = [
    "community",
    "independent",
    "silence",
    "exact",
    "pub_public40",
    "pub_market_rv",
    "pub_btceth_stack",
]
PRIMARY = [
    ("word", "trade"),
    ("error_mix", "error_control"),
    ("revision", "trade"),
    ("community", "independent"),
]


def contrasts(primary, references):
    return [(primary, k) for k in references if primary != k]


SECONDARY = (
    contrasts(
        "word",
        [
            "candle",
            "simple",
            "har",
            "ols_loghar_count",
            "byte_gate",
            "byte_cut",
            "byte_one_prob",
            "byte_no_guard",
            "byte_gini",
            "byte_spread",
            "byte_tree",
            "byte_joint",
        ],
    )
    + contrasts("trade", ["simple", "candle", "har", "ols_loghar_count", "ols_level", "ols_loghar"])
    + contrasts(
        "error_mix",
        [
            "error_soft",
            "error_direct",
            "trade",
            "test_utc_nearest",
            "test_pseudo",
            "test_continuous",
            "test_shift",
            "test_soft_fit",
            "test_utc_continuous",
        ],
    )
    + [
        ("error_words", "error_global"),
        ("test_nested_hard", "test_continuous"),
        ("test_nested_hard", "test_nested_pseudo"),
        ("test_nested_hard", "test_nested_soft"),
        ("test_utc_nested_hard", "test_utc_continuous"),
        ("test_utc_nested_hard", "test_utc_nested_soft"),
    ]
    + contrasts(
        "revision",
        ["unbinned", "revision_plain", "revision_event", "revision_sham", "revision_shape", "error_mix"],
    )
    + contrasts(
        "community",
        [
            "trade",
            "word",
            "silence",
            "exact",
            "independent_equal",
            "utc",
            "mean_clock",
            "scalar",
            "level",
            "quick",
            "direction",
            "declines",
            "common_hour",
            "scrambled",
            "pub_btc",
            "pub_eth",
            "pub_btceth",
            "pub_btceth_stack",
            "pub_public15",
            "pub_public40",
            "pub_market_rv",
            "pub_market_rv1h",
            "pub_breadth",
            "pub_pressure",
            "pub_lag1",
            "pub_lag24",
            "pub_word_emp",
            "three_bits",
            "pub_three_means",
            "stack_free",
            "public40_free",
        ],
    )
    + [
        ("silence", "independent"),
        ("exact", "independent"),
        ("independent", "trade"),
        ("stack_all", "stack_free"),
        ("stack_rest", "stack_free"),
        ("public40_rest", "public40_free"),
        ("public40_all", "public40_free"),
        ("pub_public40", "independent"),
    ]
)
MAIN = set(x for row in PRIMARY for x in row) | set(["silence", "exact", "pub_public40"])


def read(part="history", role="client", fields=None, states=False, dist=True):
    coll = {}
    files = [role]
    if dist:
        files.append(role + "-diagnostics")
    if states:
        files.append(role + "-states")
    choices = [*PERIODS] if part == "history" else [part]
    for month, period in enumerate(choices):
        for sub in files:
            with np.load(SOURCE / period / (sub + ".npz")) as inp:
                for k in inp.files:
                    if fields is not None and k not in fields and k not in ("t", "assets", "y", "u"):
                        continue
                    if k == "assets":
                        if month and not np.array_equal(assets, inp[k]):
                            raise ValueError("moved asset")
                        assets = inp[k]
                    elif k == "u":
                        coll.setdefault(k, []).append(inp[k][None])
                    else:
                        coll.setdefault(k, []).append(inp[k])
                if sub == role:
                    coll.setdefault("period", []).append(np.repeat(month, len(inp["t"])))
    return dict(assets=assets, months=choices, **{k: np.concatenate(v) for k, v in coll.items()})


def observed(d):
    gate = d["u"][d["period"], :, 0] * GATE
    y = d["y"]
    info = dict(
        n=y.size,
        events=int((y > 1).sum()),
        assets=d["assets"],
        origins=len(y),
        months=d["months"],
        rates=(y > 1).mean(0),
        activity=np.median(d["activity"], axis=0),
        gates=d["u"][:, :, 0] * GATE,
        events_by_month=[int((y[d["period"] == i] > 1).sum()) for i in range(len(d["months"]))],
    )
    out = info["scale"] = {}
    for name, flag in dict(
        rv15=(y > 1.0),
        rv60=(d["minute"] > gate),
        rv300=(d["five"] > gate),
        count=(np.abs(d["net"]) > gate),
        drawdown=(d["drawdown"] > gate),
        width=(d["width"] > gate),
    ).items():
        out[name] = dict(
            total=int(flag.sum()), matched=int((flag & (y > 1.0)).sum()), fraction=flag.mean()
        )
    return info


def metrics(p, d, name=None, rank=None):
    y = d["y"]
    t = d["t"]
    scores = prob_scores(p, y)
    if rank is None:
        rank = p
    scores["top2_misses"] = 2 - top(rank, y)
    scores["count_mse"] = (p.sum(1) - (y > 1).sum(1)) ** 2
    scores["count_mae"] = np.abs(p.sum(1) - (y > 1).sum(1))
    for k, eff in [("10", 1.0), ("20", 0.5)]:
        scores["cost" + k] = operative(p, y, 10.0, eff)["expense"]
    for k in ("tail", "crps", "distort", "median", "p90", "weight"):
        key = k + "__" + str(name)
        if key not in d:
            continue
        z = d[key]
        if k == "weight":
            scores["risk"] = (z * y - 1.0) ** 2
        elif k == "p90":
            scores.update(exceed90=y > z, pin90=(0.9 - (y < z)) * (y - z))
        elif k == "median":
            scores["absolute"] = np.abs(z - y)
        else:
            scores[k] = z
    return scores


def summary(p, d, m):
    t, y = d["t"], d["y"]
    out = dict(
        mean={k: float(z.mean(dtype="d")) for k, z in m.items()},
        p=float(p.mean(dtype="d")),
        brier_assets=m["brier"].mean(0),
        brier_months=[m["brier"][d["period"] == i].mean() for i in range(len(d["months"]))],
        calibration=calibration(p, y),
        top2=int(2 * len(y) - m["top2_misses"].sum()),
        count_rmse=float(np.sqrt(m["count_mse"].mean())),
    )
    for k, eff in [("10", 1.0), ("20", 0.5)]:
        u = operative(p, y, 10.0, eff)
        f = decisions(t, p, y, 1 / (10 * eff))
        out[k] = dict(
            **{key: float(z.sum()) for key, z in u.items()},
            **{key: int(z.sum()) for key, z in f.items() if key.startswith(("starts", "fresh"))},
        )
    return out


def detail(x, ref, d):
    q = paired(x, ref, d["t"])
    q["by_month"] = [
        float(
            (ref[i == d["period"]].mean(dtype="d") - x[i == d["period"]].mean(dtype="d"))
            * 100
            / max(ref[i == d["period"]].mean(dtype="d"), 1e-13)
        )
        for i in range(len(d["months"]))
    ]
    q["month_wins"] = sum(z > 0 for z in q["by_month"])
    if x.ndim == 2:
        q["by_asset"] = 100 * (1.0 - x.mean(0, dtype="d") / np.maximum(ref.mean(0, dtype="d"), 1e-13))
    return q


def analyze(d, pairs=None):
    out = dict(panel=observed(d), models={}, pairs={}, economic={})
    t = d["t"]
    y = d["y"]
    r = d["net"]
    prob = {k[3:]: v for k, v in d.items() if k.startswith("p__")}
    pairs = pairs or PRIMARY + SECONDARY
    needed = set(a for a, b in pairs) | set(b for a, b in pairs)
    loss = {}
    for name, p in prob.items():
        m = metrics(p, d, name, rank=d["ratio"] if name == "simple" else None)
        out["models"][name] = summary(p, d, m)
        if name in needed:
            loss[name] = {
                k: v
                for k, v in m.items()
                if k
                in (
                    "brier",
                    "nll",
                    "crps",
                    "tail",
                    "count_mse",
                    "cost10",
                    "cost20",
                    "risk",
                    "pin90",
                    "top2_misses",
                )
                and (name in MAIN or k in ("brier", "tail", "crps"))
            }
    for x, ref in pairs:
        if x not in prob or ref not in prob:
            continue
        name = x + "/" + ref
        main = (x, ref) in PRIMARY
        result = out["pairs"][name] = {}
        for key, a in loss[x].items():
            if key not in loss[ref]:
                continue
            if key not in ("brier", "tail", "crps", "risk") and not (
                main or (x == "community" and ref in ("silence", "exact", "pub_public40"))
            ):
                continue
            z = detail(a, loss[ref][key], d)
            result[key] = z
        for label, e in [("10", 1.0), ("20", 0.5)]:
            result[label] = decisive(prob[x], prob[ref], y, 10.0, e)
    primary = [out["pairs"][a + "/" + b]["brier"] for a, b in PRIMARY if a + "/" + b in out["pairs"]]
    for z, adj in zip(primary, holm([x["blocks"]["168"]["p"] for x in primary])):
        z["holm"] = adj
    for key, position in [
        ("full", np.ones_like(y)),
        ("half", np.full_like(y, 0.5)),
        ("trailing", 1.0 / np.maximum(1.0, d["ratio"])),
    ]:
        out["economic"][key] = strategy(t, position, r, y)
    for name in (
        DIRECT
        + ERROR
        + REVISION
        + MESSAGE
        + ["byte_one_prob", "byte_tree", "byte_spread", "byte_gini", "byte_joint"]
    ):
        if name not in prob:
            continue
        key = "weight__" + name
        if key in d:
            out["economic"][name] = strategy(t, d[key], r, y)
        out["economic"][name + "_cut"] = strategy(t, np.where(prob[name] >= 0.2, 0.5, 1.0), r, y)
    return out


def display(report):
    print("n", report["panel"]["n"], "events", report["panel"]["events"], flush=True)
    for name in [
        "word/trade",
        "word/candle",
        "trade/candle",
        "error_mix/error_control",
        "revision/trade",
        "community/independent",
        "community/silence",
        "community/exact",
        "community/pub_public40",
        "community/pub_market_rv",
        "community/trade",
        "stack_rest/stack_free",
    ]:
        if name not in report["pairs"]:
            continue
        z = report["pairs"][name]
        q = z["brier"]
        lo, hi = q["blocks"]["168"]["percent"]
        print(
            name,
            "%.3f%% [%.3f, %.3f]" % (q["percent"], lo, hi),
            "wins",
            q["wins"],
            q["month_wins"],
            "20",
            z["20"]["saved"],
            flush=True,
        )


def run(part, role):
    d = read(part, role)
    z = analyze(d)
    write(SOURCE / (part + "-" + role + ".json"), z)
    display(z)


if __name__ == "__main__":
    opt = argparse.ArgumentParser()
    opt.add_argument("--parts", nargs="+", default=["history", "blind"])
    opt.add_argument("--roles", nargs="+", default=["client", "sender"])
    args = opt.parse_args()
    for key in args.parts:
        for role in args.roles:
            run(key, role)
