"""Compare fixed-backbone arms on the *same* next symbols and buffered hour.

One prediction row is one asset at a fixed hourly origin. Average distributions
across independent seeds. For the joint next-symbol probability, marginalize
over the seed once per vector, not separately for the four labels.
"""

from pathlib import Path
import sys, argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from scipy.special import logsumexp
import numpy as np
from language.tape import PATH
from language.stream import SEASONS
from language.fit import ckpt, stem, SEEDS
from engine.market import GATE, save, ROOT
from engine.codec import AT, predicted_cdf
from engine.law import survival
from study.stats import write, paired, scores, calibration, operative, top

MODES = ["word", "base", "shape", "soft", "raw", "raw_word", "raw_soft", "raw_shape", "candle"]
PAIRS = [
    ("word", "base"),
    ("word", "shape"),
    ("word", "candle"),
    ("word", "raw"),
    ("word", "soft"),
    ("raw_word", "raw"),
    ("raw_word", "raw_shape"),
    ("raw_word", "raw_soft"),
    ("soft", "raw"),
    ("raw", "candle"),
]


def load(arm, seed, season, aux=1.0, device="cpu"):
    path = (
        ckpt(arm, "oct", seed, aux).with_suffix(".npz")
        if season == "nov"
        else PATH / "runs" / season / (stem(arm, seed, aux) + ".npz")
    )
    if not path.exists():
        if season == "nov":
            raise FileNotFoundError(path)
        from language.fit import read, predict

        model = read(ckpt(arm, "fit", seed, aux), device)
        v = predict(model, season, device)
        save(path, **v)
        return v
    with np.load(path) as z:
        return dict(z)


def next_loss(logp):
    sums = np.cumsum(logp.astype(float), axis=-1)
    cum = -(logsumexp(sums, axis=0) - np.log(len(sums)))
    return np.diff(cum, axis=-1, prepend=0.0)


def direct(season="nov", device="cpu", modes=None, dest=None):
    modes = modes or MODES + (["permute"] if season == "nov" else [])
    report = {}
    paired_scores = {}
    games = {}
    data = {}
    for key in modes:
        r = [load(key, s, season, device=device) for s in SEEDS]
        ref = r[0]
        t, assets = ref["t"], ref["sym"]
        a = len(assets)
        panel = lambda x: x.reshape(a, -1).T
        y = panel(ref["y"][:, 0].astype(float) / GATE)
        if not data:
            data = dict(
                t=t,
                symbols=assets,
                y=y,
                actual=ref["y"].reshape(a, -1, 3).transpose(1, 0, 2),
                targets=ref["next"].reshape(a, -1, 4).transpose(1, 0, 2),
            )
        params = np.stack([v["pars"] for v in r])
        law = predicted_cdf(params).reshape(a, len(t), -1).transpose(1, 0, 2)
        c = next_loss(np.stack([v["logp"] for v in r]))
        p = law[..., AT]
        m = scores(law, y)
        m["joint"] = panel(c.sum(1))
        m["ipd"] = panel(c[:, :3].sum(1))
        m["i"] = panel(c[:, 0])
        m["next_w"] = panel(c[:, 3])
        m["cost10"] = operative(p, y, 10.0, 1.0)["expense"]
        m["cost20"] = operative(p, y, 10.0, 0.5)["expense"]
        m["top2"] = top(p, y)
        z = survival(params, np.log(GATE))
        individual = []
        for j, s in enumerate(SEEDS):
            individual.append(
                dict(
                    seed=s,
                    brier=float(((panel(z[j]) - (y > 1)) ** 2).mean()),
                    joint=-float(r[j]["logp"].sum(-1).mean()),
                )
            )
        report[key] = dict(
            mean={k: float(u.mean()) for k, u in m.items()},
            observed=float((y > 1.0).mean()),
            predicted=float(p.mean()),
            hit2=int(m["top2"].sum()),
            coverage90=float(1 - m["over90"].mean()),
            token=c.mean(0),
            calibration=calibration(p, y),
            individual=individual,
        )
        games[key] = {
            k: v
            for k, v in m.items()
            if k in ("joint", "ipd", "brier", "tail", "crps", "i", "next_w", "cost10", "cost20")
        }
        data[key] = p
        data[key + "_joint"] = m["joint"].astype("f")
        data[key + "_ipd"] = m["ipd"].astype("f")
        data[key + "_pars"] = params
        print(
            key,
            "joint %.5f brier %.7f P %.5f crps %.6f tail %.6f"
            % (m["joint"].mean(), m["brier"].mean(), p.mean(), m["crps"].mean(), m["tail"].mean()),
            flush=True,
        )
    pairs = PAIRS + ([("word", "permute")] if "permute" in games else [])
    for left, right in pairs:
        if left not in games or right not in games:
            continue
        pair = paired_scores[left + "_" + right] = {}
        for k in games[left]:
            pair[k] = paired(games[left][k], games[right][k], t)
        w = pair["brier"]
        print(
            left,
            right,
            "Brier %.4f" % w["percent"],
            np.round(w["blocks"]["168"]["percent"], 3),
            "joint %.4f" % pair["joint"]["percent"],
            "wins",
            w["wins"],
            flush=True,
        )
    out = dict(
        t=[int(t[0]), int(t[-1])],
        origins=len(t),
        assets=list(assets),
        count=len(t) * a,
        observed=int((y > 1).sum()),
        models=report,
        pairs=paired_scores,
    )
    path = dest or PATH / "score"
    write(path / (season + ".json"), out)
    save(path / (season + ".npz"), **data)
    return out


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    p.add_argument("--season", choices=["nov", "blind"], default="nov")
    p.add_argument("--device", default="cpu")
    p.add_argument("--modes", nargs="+")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    direct(a.season, a.device, a.modes, a.out)
