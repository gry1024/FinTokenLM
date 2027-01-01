"""Outcome-only loss and rate comparisons, independently of code predictability."""

from __future__ import annotations
from pathlib import Path
import sys, argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from scipy.special import logsumexp
from engine.market import GATE, save
from engine.codec import predicted_cdf, AT
from engine.law import survival
from study.stats import paired, scores, write
from study.sequence import next_loss
from study.generative import evaluate as draw_scores
from innovation.order import PATH
from language.fit import SEEDS


def compare(a, b, t):
    return {k: paired(x, b[k], t) for k, x in a.items() if k in b}


def arrays(seq, arm, seeds, season, device, draws):
    holder = []
    for seed in seeds:
        if seq:
            p = PATH / "decoder/results" / season / f"{arm}-{seed}-{draws}-3600.npz"
            with np.load(p) as z:
                v = dict(z)
        else:
            from innovation.fit import evaluate

            v = evaluate(arm, seed, device, season)
        holder.append(v)
    t = v["t"]
    symbols = v["assets" if seq else "sym"]
    truth = v["y"]
    panel = lambda x: x.reshape(len(symbols), len(t)).T
    y = panel(truth[:, 0].astype("d") / GATE)
    logits = np.stack([r["logp"] for r in holder])
    pars = np.stack([r["pars"] for r in holder])
    pred = predicted_cdf(pars).reshape(len(symbols), len(t), -1).transpose(1, 0, 2)
    m = scores(pred, y)
    p = pred[..., AT]
    data = dict(p=p, pars=pars)
    keep = {k: m[k] for k in ("brier", "crps", "tail")}
    if seq:
        log = logits.reshape(len(seeds), len(truth), -1)
        factors = next_loss(log).reshape(len(truth), 13, 3)
        keep["ipd"] = panel(factors.sum(2).mean(1))
        keep["first"] = panel(factors[:, 0].sum(1))
        keep["last"] = panel(factors[:, -1].sum(1))
        keep["after_gap"] = panel(factors[:, 1:].sum(2).mean(1))
        data["steps"] = factors.mean(0)
        if draws:
            scores_ = []
            for i in range(0, len(truth), 1024):
                g = slice(i, i + 1024)
                x = np.concatenate([r["samples"][g] for r in holder], axis=1)
                scores_.append(draw_scores(x, truth[g]))
            for k in ("brier", "vol_crps", "tail", "direction", "count_crps", "return_crps", "p", "up"):
                val = panel(np.concatenate([part[k] for part in scores_]))
                (data if k in ("p", "up") else keep)["ar_" + k] = val
    else:
        factors = next_loss(logits)
        keep["ipd"] = panel(factors.sum(1))
    for j, key in enumerate(["i", "pace", "shape"]):
        keep[key] = panel(factors[..., j].reshape(len(truth), -1).mean(1))
    indiv = survival(pars, np.log(GATE))
    report = {k: float(q.mean()) for k, q in keep.items()}
    report.update(
        mean_p=float(p.mean()),
        mean_y=float((y > 1).mean()),
        brier_by_seed=((indiv - (truth[None, :, 0] > GATE)) ** 2).mean(1),
        ipd_by_seed=-logits.sum(-1).reshape(len(seeds), -1).mean(1),
    )
    if draws:
        report.update(mean_ar_p=float(data["ar_p"].mean()))
    data.update({k: z.astype("f") for k, z in keep.items()})
    return t, symbols, y, report, data, keep


PAIRS = [
    ("word", "base"),
    ("word", "shape"),
    ("word", "raw"),
    ("word", "candle"),
    ("word", "soft"),
    ("raw_word", "raw"),
    ("raw_word", "raw_shape"),
    ("raw_word", "raw_soft"),
    ("delta", "base"),
    ("delta", "word"),
    ("delta", "raw"),
    ("delta", "shape"),
    ("delta", "candle"),
    ("delta", "delta_soft"),
    ("path", "delta"),
    ("path", "base"),
    ("path", "raw"),
    ("path", "rich"),
    ("path", "U"),
    ("path", "candle"),
    ("path", "path_soft"),
    ("path", "x+U"),
    ("x+order", "raw"),
    ("x+order", "raw_word"),
    ("x+order", "x+U"),
    ("x+order", "x+order_soft"),
    ("x+path", "raw"),
    ("x+path", "x+U"),
    ("x+delta", "raw"),
    ("x+rich", "raw"),
    ("x+U", "raw"),
]


def run(arms, seeds, season, device, seq, draws, dest=None):
    name = "conditional" if seq else "direct"
    total = {}
    stats = {}
    summary = {}
    for arm in arms:
        t, s, y, report, data, keep = arrays(seq, arm, seeds, season, device, draws)
        if not total:
            total = dict(t=t, symbols=s, y=y)
        total.update({arm + "_" + k: z for k, z in data.items()})
        stats[arm] = keep
        summary[arm] = report
        print(
            arm,
            *(
                f"{k}={report[k]:.7f}"
                for k in ["brier", "ipd", "crps", "ar_brier", "ar_vol_crps"]
                if k in report
            ),
            flush=True,
        )
    records = {}
    for a, b in PAIRS:
        if a not in stats or b not in stats:
            continue
        records[a + " / " + b] = z = compare(stats[a], stats[b], t)

        def gain(k):
            v = z[k]
            low, high = v["blocks"]["168"]["percent"]
            return f"{k}: {v['percent']:.3f} ({low:.3f},{high:.3f})"

        print(
            a,
            b,
            *(
                gain(k)
                for k in (["ipd", "ar_brier", "ar_vol_crps"] if draws else ["brier", "ipd"])
                if k in z
            ),
            flush=True,
        )
    out = dest or PATH / "assess"
    write(
        out / f"{name}-{season}.json", dict(seeds=list(seeds), n=y.size, models=summary, pairs=records)
    )
    save(out / f"{name}-{season}.npz", **total)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--season", default="nov", choices=["nov", "blind"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--draws", type=int, default=0)
    p.add_argument("--conditional", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    run(a.arms, a.seeds, a.season, a.device, a.conditional, a.draws, a.out)
