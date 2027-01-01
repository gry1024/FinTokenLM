"""Rolling versions of the observable-only sequence learner and its controls."""

from __future__ import annotations
import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from threadpoolctl import threadpool_limits
import torch
import numpy as np
from torch.nn.functional import pad
from study.comparison_train import fit_model
from study.calendar_training import SEEDS
from language.model import Model, inputs
from language.lexicon import Lexicon
from innovation.fit import loss, layout
from cohort.panel import periods, lexicon, home
from development.source import load_spec, encode, predictors, folder

VARIANTS = (
    "raw",
    "raw_word",
    "raw_soft",
    "raw_shape",
    "x+delta",
    "x+delta_soft",
    "x+order",
    "x+order_soft",
    "x+U",
    "x+obs",
    "candle",
    "word",
    "base",
)
HARD = ("delta", "order")
EXTRAS = ("delta", "order", "delta_soft", "order_soft", "U", "obs")


def extra(panel, s, raw, sub, x, k, a, c, sel):
    if not hasattr(panel, "spec"):
        panel.spec = load_spec(panel.group, panel.month)
    _, stamps, u = raw
    f = predictors(panel.group, s, stamps[sub], x, c, u, panel.lex)
    return encode(f[sel], panel.spec)


def training_arrays(group, m, device):
    path = home(group) / "walk" / m / "sequence" / "inputs"
    ext = folder(group, m) / "input"
    stamps = np.load(path / "time.npy")
    data = {}
    for k in ("ids", "ac", "cal", "x", "k", "y", "z", *EXTRAS):
        root = ext if k in EXTRAS else path
        x = np.load(root / f"{k}.npy", mmap_mode="r")
        y = x.reshape(-1, *x.shape[2:])
        data[k] = torch.tensor(y, device=device, dtype=torch.long if k in ("ids", *HARD) else None)
    return stamps, data


def model(lex, spec, source, arm, seed, device):
    torch.manual_seed(seed)
    kind, key = layout(arm) if arm != "x+obs" else ("raw_soft", "obs")
    net = Model(lex, kind)
    use = {k: source[k] for k in inputs(kind)}
    if key in HARD:
        net.extra = "permute"
        net.book.copy_(torch.as_tensor(spec[key + "_book"], dtype=torch.float32))
        use["stale"] = source[key]
    elif key:
        values = source[key]
        use["z"] = pad(values, (0, 66 - values.size(-1))) if values.size(-1) < 66 else values
    return net.to(device), use


def fit(group, m, device, arms=VARIANTS):
    lex = lexicon(group, m)
    spec = load_spec(group, m)
    entry = folder(group, m)
    times, raw = training_arrays(group, m, device)
    for seed in SEEDS:
        for arm in arms:
            file = entry / f"{arm}-{seed}.pt"
            if file.exists():
                continue
            t0 = time.perf_counter()
            net, use = model(lex, spec, raw, arm, seed, device)
            fit_model(net, seed, times, use, device, loss=loss)
            tmp = file.with_suffix(".working")
            torch.save(
                dict(
                    arm=arm,
                    seed=seed,
                    period=m,
                    params={k: v.detach().cpu() for k, v in net.state_dict().items()},
                ),
                tmp,
            )
            tmp.replace(file)
            print(m, arm, seed, round(time.perf_counter() - t0, 2), flush=True)
            del net, use
    print("ready", m, flush=True)


def member(panel, arm, seed):
    net, use = model(panel.lex, panel.spec, panel.data, arm, seed, panel.ix.device)
    file = folder(panel.group, panel.month) / f"{arm}-{seed}.pt"
    params = torch.load(file, map_location="cpu", weights_only=True)
    net.load_state_dict(params["params"])
    return net.eval(), use


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=("client", "early"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--periods", nargs="+")
    p.add_argument("--arms", nargs="+", choices=VARIANTS)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    with threadpool_limits(2):
        for m in a.periods or periods(a.group):
            fit(a.group, m, a.device, a.arms or VARIANTS)
