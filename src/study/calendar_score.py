"""Evaluate each frozen month, always with the vocabulary from the same fit.
The time dimension, and the order within each simultaneous snapshot, are
identical to study.forecast. Log scores use a mixture of joint probabilities.
"""

from __future__ import annotations
import sys, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import CACHE, save, GATE
from engine.codec import predicted_cdf, AT
from engine.law import survival
from exp.window import PERIODS
from language.tape import prepare
from language.stream import prepare_market, LENGTH
from language.lexicon import Lexicon
from study.evidence import definition, inputs
from study.calendar_training import folder, ARMS, SEEDS
from study.stats import scores, paired, write, holm, operative, top, calibration
from study.sequence import next_loss

SAVE = CACHE / "evaluation"
META = ("t", "assets", "y", "targets", "actual")
PRIMARY = [("word", "base"), ("raw_word", "raw")]
SECONDARY = [
    ("word", "shape"),
    ("word", "soft"),
    ("word", "raw"),
    ("word", "candle"),
    ("raw", "candle"),
    ("base", "candle"),
    ("soft", "raw"),
]
KEYS = (
    "brier",
    "nll",
    "crps",
    "tail",
    "joint",
    "ipd",
    "i",
    "pace",
    "shape",
    "next_w",
    "cost10",
    "cost20",
    "count_mse",
    "top2_loss",
)


def tensors(period, role, lex, device):
    import torch

    assets, start, stop = definition(period, role)
    data = {}
    for sym in assets:
        b, t, u = inputs(period, role, sym)
        j = np.searchsorted(t, start) - LENGTH + 1
        end = np.searchsorted(t, stop - 3900, side="right")
        sub = slice(j - 72, end + 14)
        x, k, a, c = prepare(b[sub], t[sub], u)
        d = prepare_market(dict(x=x, k=k, a=a, c=c, t=t[sub]), lex)
        for key, z in d.items():
            data.setdefault(key, []).append(z[72 : len(z) - 13])
    times = np.stack(data.pop("time"))
    if not np.array_equal(times[:, LENGTH - 1], np.repeat(start, len(assets))):
        raise ValueError("history cut")
    raw = {
        k: torch.tensor(np.concatenate(v), device=device, dtype=torch.long if k == "ids" else None)
        for k, v in data.items()
    }
    return times, assets, raw


def run(period, role, device):
    import torch
    from language.fit import predict
    from language.model import Model

    dest = SAVE / period / (role + "-transformer.npz")
    if dest.exists():
        return
    path = folder(period)
    lex = Lexicon(path / "lexicon.npz")
    info = tensors(period, role, lex, device)
    out = {}
    for arm in ARMS:
        record = []
        for seed in SEEDS:
            state = torch.load(path / f"{arm}-{seed}.pt", map_location=device, weights_only=True)
            net = Model(lex, arm).to(device)
            net.load_state_dict(state["params"])
            pred = predict(net, period, device, given=info)
            record.append(pred)
        t = pred["t"]
        assets = pred["sym"]
        view = lambda x: x.reshape(len(assets), len(t), -1).transpose(1, 0, 2)
        if not out:
            actual = view(pred["y"])
            out = dict(
                t=t,
                assets=assets,
                y=actual[..., 0].astype("d") / GATE,
                targets=view(pred["next"]),
                actual=actual,
            )
        y = out["y"]
        params = np.stack([r["pars"] for r in record])
        logits = np.stack([r["logp"] for r in record])
        values = view(predicted_cdf(params))
        p = values[..., AT]
        loss = scores(values, y)
        ipdw = view(next_loss(logits))
        per_seed = np.stack([view(survival(v, np.log(GATE)))[..., 0] for v in params])
        out["probs__" + arm] = per_seed.astype("f")
        out["likelihood__" + arm] = logits
        out["pars__" + arm] = params
        out["p__" + arm] = p.astype("f")
        loss.update(
            joint=ipdw.sum(-1),
            ipd=ipdw[..., :3].sum(-1),
            i=ipdw[..., 0],
            pace=ipdw[..., 1],
            shape=ipdw[..., 2],
            next_w=ipdw[..., 3],
            cost10=operative(p, y, 10.0, 1.0)["expense"],
            cost20=operative(p, y, 10.0, 0.5)["expense"],
            count_mse=(p.sum(1) - (y > 1.0).sum(1)) ** 2,
            top2_loss=2 - top(p, y),
        )
        for k, z in loss.items():
            out[k + "__" + arm] = np.asarray(z, dtype="f")
    save(dest, **out)
    print("saved", period, role, "n", out["y"].size, flush=True)


def merge(role):
    arrays = {}
    for i, period in enumerate(PERIODS):
        with np.load(SAVE / period / f"{role}-transformer.npz") as z:
            for k in z.files:
                if k.startswith(("pars__", "likelihood__")) or k in ("actual", "targets"):
                    continue
                if k == "assets":
                    if i and not np.array_equal(assets, z[k]):
                        raise ValueError("asset order")
                    assets = z[k]
                    continue
                arrays.setdefault(k, []).append(z[k])
            arrays.setdefault("month", []).append(np.repeat(i, len(z["t"])))
    return dict(
        assets=assets,
        **{k: np.concatenate(v, axis=1 if k.startswith("probs__") else 0) for k, v in arrays.items()},
    )


def summarize(role):
    z = merge(role)
    t = z["t"]
    v = z["y"]
    month = z["month"]
    out = dict(
        assets=list(z["assets"]),
        count=v.size,
        events=int((v > 1).sum()),
        origins=len(t),
        periods=PERIODS,
        models={},
        pairs={},
    )
    for arm in ARMS:
        k = lambda name: z[name + "__" + arm]
        p = k("p")
        out["models"][arm] = dict(
            mean={j: k(j).mean(dtype="d") for j in KEYS},
            p=p.mean(dtype="d"),
            hits2=int(2 * len(t) - k("top2_loss").sum()),
            coverage90=1 - k("over90").mean(),
            calibration=calibration(p, v),
            seeds=((k("probs") - (v[None] > 1)) ** 2).mean((1, 2)),
            monthly=[k("brier")[month == i].mean() for i in range(len(PERIODS))],
        )
    pvals = []
    for a, b in PRIMARY + SECONDARY:
        pair = out["pairs"][a + "/" + b] = {}
        for k in KEYS:
            x = z[k + "__" + a]
            ref = z[k + "__" + b]
            detail = paired(x, ref, t)
            detail["months"] = [
                float(100 * (1 - x[month == i].mean(dtype="d") / ref[month == i].mean(dtype="d")))
                for i in range(len(PERIODS))
            ]
            if x.ndim == 2:
                detail["by_asset"] = 100 * (1 - x.mean(0, dtype="d") / ref.mean(0, dtype="d"))
            pair[k] = detail
        q = pair["brier"]
        if (a, b) in PRIMARY:
            pvals.append(q["blocks"]["168"]["p"])
        print(
            role,
            a,
            b,
            "Brier %.4f" % q["percent"],
            np.round(q["blocks"]["168"]["percent"], 3),
            "months",
            sum(v > 0 for v in q["months"]),
            "ipd %.4f" % pair["ipd"]["percent"],
            "tail %.4f" % pair["tail"]["percent"],
            flush=True,
        )
    for (a, b), corrected in zip(PRIMARY, holm(pvals)):
        out["pairs"][a + "/" + b]["brier"]["holm"] = corrected
    write(SAVE / (role + "-calendar.json"), out)
    return out


if __name__ == "__main__":
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("periods", nargs="*")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--roles", nargs="+", default=["client", "sender"])
    opt = p.parse_args()
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(2)
    with threadpool_limits(2):
        for i in opt.periods or PERIODS:
            for name in opt.roles:
                run(i, name, opt.device)
        if not opt.periods:
            for name in opt.roles:
                summarize(name)
