"""Score the preannounced high-volatility and normal regimes.

Do not use the preceding *label*. That interval still has five minutes left
at forecast time. Only realized volatility up to t defines a regime.
"""

from __future__ import annotations
from pathlib import Path
import sys, argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import CACHE, GATE
from language.lexicon import Lexicon
from language.tape import PATH
from language.stream import cache
from study.market_results import read, detail, SOURCE
from study.stats import paired, sums, starts, align, holm, write, operative, decisive
from study.generative import SEEDS, evaluate, entries
from exp.window import PERIODS


def mixture(left, right, high, t, block=168, reps=6000):
    """Difference in absolute gains; the two estimates use identical blocks."""
    diff = right.astype(float) - left
    ix, n = align(t)

    def total(x):
        a = np.zeros(n)
        a[ix] = x.sum(1)
        return a

    used = starts(n, block, reps, 22017 + block)

    def mean(mask):
        num = sums(total(diff * mask), used, block)
        den = sums(total(mask), used, block)
        return np.divide(num, den, out=np.full_like(den, np.nan), where=den > 0)

    sample = mean(high) - mean(~high)
    sample = sample[np.isfinite(sample)]
    truth = diff[high].mean() - diff[~high].mean()
    p = (1 + np.sum(np.abs(sample - truth) >= abs(truth))) / (1 + len(sample))
    return dict(effect=truth, ci=np.quantile(sample, [0.025, 0.975]), p=p, draws=len(sample))


def bundle(part, role):
    d = read(part, role, fields={"rv_hour"}, dist=False)
    if part == "blind":
        if role != "client":
            raise ValueError("no sender path rollout in Dec.")
        with np.load(PATH / "score/blind-ar.npz") as z:
            v = dict(z)
        t = d["t"]
        symbols = d["assets"]
        if not np.array_equal(t, v["t"]) or not np.array_equal(symbols, v["symbols"]):
            raise ValueError("sequence calendar")
        folder = cache("blind")
        times = np.load(folder / "time.npy", mmap_mode="r")
        codes = np.load(folder / "ids.npy", mmap_mode="r")
        loc = np.searchsorted(times[0], t)
        history = codes[:, loc[:, None] + np.arange(-11, 1), 0]
        v["past_i"] = np.linalg.norm(Lexicon().amp[history], axis=2).T / GATE
        for arm in ("word", "base"):
            for seed in SEEDS:
                rec = entries(arm, "blind", [seed], 128)[0]
                values = evaluate(rec["samples"], rec["y"])
                for name in ("brier", "vol_crps", "count_crps", "tail"):
                    v[f"{arm}_{seed}_{name}"] = values[name].reshape(len(symbols), -1).T
        with np.load(PATH / "score/blind.npz") as z:
            from engine.codec import predicted_cdf
            from study.stats import scores

            for arm in ("word", "base", "raw", "raw_word", "soft", "candle", "shape"):
                a = z[arm + "_pars"]
                law = predicted_cdf(a).reshape(len(symbols), len(t), -1).transpose(1, 0, 2)
                q = scores(law, d["y"])
                for key in ("brier", "crps", "tail"):
                    v[arm + "_direct_" + key] = q[key]
    else:
        joined = {}
        for i, m in enumerate(PERIODS):
            for suffix in ("-ar", "-transformer"):
                with np.load(SOURCE / m / (role + suffix + ".npz")) as z:
                    if not np.array_equal(z["assets"], d["assets"]):
                        raise ValueError("different instruments")
                    if not np.array_equal(z["t"], d["t"][d["period"] == i]):
                        raise ValueError("different origins")
                    for k in z.files:
                        if k in ("assets", "t"):
                            continue
                        if suffix == "-transformer":
                            if k.split("__")[0] not in ("brier", "crps", "tail"):
                                continue
                            key, arm = k.split("__")
                            name = arm + "_direct_" + key
                        else:
                            name = k
                        joined.setdefault(name, []).append(z[k])
        v = {k: np.concatenate(vals) for k, vals in joined.items()}
    if not np.array_equal(v["actual"][..., 0] > GATE, d["y"] > 1):
        raise ValueError("different outcomes")
    return {**d, **v}


def activity_threshold(d):
    p = d["word_p"]
    q = d["base_p"]
    return p, q


def analyze(d, high, extended):
    out = {}
    t = d["t"]
    p, r = activity_threshold(d)
    y = d["y"]
    for name, m in [("high", high), ("normal", ~high), ("all", np.ones_like(high))]:
        z = out[name] = dict(
            n=m.sum(), active=(m & (y > 1)).sum(), expected=p[m].mean(), baseline=r[m].mean()
        )
        z["alerts"] = {}
        for k, eff in [("10", 1.0), ("20", 0.5)]:
            alert = z["alerts"][k] = dict(compare=decisive(p[m], r[m], y[m], 10.0, eff))
            for arm, prob in [("word", p), ("base", r)]:
                alert[arm] = {k: x.sum() for k, x in operative(prob[m], y[m], 10.0, eff).items()}

        def use(x):
            return np.where(m, x, np.nan)

        for key in ("vol_crps", "brier", "tail", "direction", "count_crps", "return_crps"):
            zz = z[key] = paired(use(d["word_" + key]), use(d["base_" + key]), t)
            if key in ("vol_crps", "brier", "count_crps", "tail"):
                zz["by_seed"] = [
                    float(100 * (1.0 - d[f"word_{s}_{key}"][m].mean() / d[f"base_{s}_{key}"][m].mean()))
                    for s in SEEDS
                ]
                zz["by_month"] = []
                for j in range(len(d["months"])):
                    pick = m & (d["period"] == j)[:, None]
                    zz["by_month"].append(
                        100 * (1.0 - d["word_" + key][pick].mean() / d["base_" + key][pick].mean())
                    )
        if extended:
            for k in ("crps", "brier", "tail"):
                z[k + "_direct"] = {
                    a: float(d[a + "_direct_" + k][m].mean())
                    for a in ("word", "base", "raw", "raw_word", "soft", "shape", "candle")
                }
                z[k + "_direct_pair"] = paired(use(d["word_direct_" + k]), use(d["base_direct_" + k]), t)
    cmp = out["interaction"] = {
        str(b): mixture(d["word_vol_crps"], d["base_vol_crps"], high, t, b) for b in (24, 72, 168)
    }
    main = out["high"]["vol_crps"]
    main["holm"], cmp["168"]["holm"] = holm([main["blocks"]["168"]["p"], cmp["168"]["p"]])
    return out


def run(part, role):
    d = bundle(part, role)
    a = d["rv_hour"] > 1.0
    b = d["past_i"] > 1.0
    output = dict(code_match=float((a == b).mean()), months=d["months"], assets=d["assets"])
    for label, high in (("market", a), ("tokens", b)):
        output[label] = z = analyze(d, high, label == "market")
        for k in ("high", "normal", "all"):
            val = z[k]["vol_crps"]
            print(
                part,
                role,
                label,
                k,
                z[k]["n"],
                "CRPS %.3f" % val["percent"],
                np.round(val["blocks"]["168"]["percent"], 2),
                "Brier %.3f" % z[k]["brier"]["percent"],
                "tail %.3f" % z[k]["tail"]["percent"],
                flush=True,
            )
        print("interaction", z["interaction"]["168"], flush=True)
    write(SOURCE / f"{part}-{role}-ar.json", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["blind", "history"])
    p.add_argument("roles", nargs="*")
    args = p.parse_args()
    for r in args.roles or (["client"] if args.part == "blind" else ["client", "sender"]):
        run(args.part, r)
