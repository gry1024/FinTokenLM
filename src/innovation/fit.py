"""Learn to forecast observables with and without conditional innovations.

No gradient is assigned for predicting a code that was itself constructed by the
encoder. The three next physical components and the buffered hourly volatility
distribution are the only targets. The architecture, schedule and mini-batches
are paired across arms. All computations strictly use past information at inference.
"""

from __future__ import annotations
import sys, math, time, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
import torch
from torch.nn import functional as F

from engine.market import save, GATE
from engine.law import survival
from language.fit import SEEDS, device_data, predict
from language.model import Model, hour_loss
from language.stream import chunks, LENGTH, WARM
from language.lexicon import Lexicon
from innovation.teacher import Innovation, DEST
from innovation.order import PATH
from innovation.stream import frame, NAMES

# Prefix x+ means the 64-dimensional continuous stream is already given.
STOCK = ("word", "base", "candle", "raw", "raw_word", "shape", "soft", "raw_soft", "raw_shape")
WEIGHT = 1.5


def layout(arm):
    if arm in STOCK:
        return arm, None
    raw = arm.startswith("x+")
    feat = arm.removeprefix("x+")
    if feat in NAMES:
        return ("raw_word" if raw else "word"), feat
    if feat.endswith("_soft") or feat == "U":
        return ("raw_soft" if raw else "soft"), feat
    raise ValueError(arm)


def example(arm, season, device):
    kind, more = layout(arm)
    times, symbols, raw = device_data(season, kind, device)
    if more:
        x = frame(season, more)
        if more in NAMES:
            raw["ids"][:, 3] = torch.as_tensor(x.ravel().copy(), device=device, dtype=torch.long)
        else:
            z = torch.tensor(x.reshape(-1, x.shape[-1]), device=device)
            raw["z"] = F.pad(z, (0, 66 - z.shape[-1])) if more == "U" else z
    return times, symbols, raw


def neural(arm, device):
    kind, more = layout(arm)
    net = Model(Lexicon(), kind)
    if more in NAMES:
        table = Innovation().spec[more + "_book"]
        net.book.copy_(torch.tensor(table, dtype=torch.float32))
    return net.to(device)


def loss(model, data, labels):
    h, _ = model.encoder(data)
    logits, future = model.read(h[:, WARM:], data["ac"][:, WARM:, model.scale], labels[:, WARM:])
    nll = [F.nll_loss(p.flatten(0, -2), labels[:, WARM:, j].flatten()) for j, p in enumerate(logits[:3])]
    aux = hour_loss(data["y"][:, WARM:, 0], future, model.offsets)
    return sum(nll) + WEIGHT * aux, torch.stack([*nll, aux]).detach()


def model_path(arm, seed, season):
    return (DEST if season == "fit" else PATH / "runs" / season) / f"{arm}-{seed}.pt"


def read(arm, seed, device, season="fit"):
    file = model_path(arm, seed, season)
    m = neural(arm, device)
    m.load_state_dict(torch.load(file, map_location=device, weights_only=True)["params"])
    return m.eval()


def evaluate(arm, seed, device, season="nov", model=None):
    file = PATH / "scores" / season / f"{arm}-{seed}.npz"
    if file.exists():
        with np.load(file) as z:
            return dict(z)
    if model is None:
        model = read(arm, seed, device, "oct" if season == "nov" else "fit")
    val = predict(model, season, device, given=example(arm, season, device))
    for k in ("next", "logp", "argmax"):
        val[k] = val[k][:, :3]
    save(file, **val)
    return val


def train(arm, seed, season, device, epochs=8, batch=32):
    file = model_path(arm, seed, season)
    if file.exists():
        if season == "oct":
            evaluate(arm, seed, device)
        return
    t0 = time.perf_counter()
    print("fit", arm, season, seed, flush=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = neural(arm, device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0025, weight_decay=0.025, betas=(0.9, 0.97), fused=device == "cuda"
    )
    times, _, raw = example(arm, season, device)
    span = torch.arange(LENGTH, device=device)
    for ep in range(epochs):
        idx = chunks(times, rng)
        part = torch.as_tensor(idx, device=device).split(batch)
        net.train()
        logs = []
        for j, starts in enumerate(part):
            pos = (ep + j / len(part)) / epochs
            opt.param_groups[0]["lr"] = (
                0.0025 * min(1.0, (pos + 0.003) / 0.06) * (0.08 + 0.46 * (1 + math.cos(pos * math.pi)))
            )
            rows = starts[:, None] + span
            features = {k: v[rows] for k, v in raw.items()}
            with torch.autocast(device_type=device, enabled=device == "cuda", dtype=torch.bfloat16):
                value, bits = loss(net, features, raw["ids"][rows + 1, :])
            opt.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
            logs.append(bits)
    elapsed = time.perf_counter() - t0
    print(
        "trained",
        arm,
        seed,
        round(elapsed, 2),
        torch.stack(logs).mean(0).cpu().numpy().round(5),
        flush=True,
    )
    file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            arm=arm,
            seed=seed,
            season=season,
            epochs=epochs,
            params={k: v.detach().cpu() for k, v in net.state_dict().items()},
        ),
        file,
    )
    del raw, opt
    if season == "oct":
        val = evaluate(arm, seed, device, model=net)
        p = survival(val["pars"], np.log(GATE))
        brier = np.mean((p - (val["y"][:, 0] > GATE)) ** 2)
        print(
            "result",
            arm,
            seed,
            "Brier",
            round(float(brier), 7),
            "IPD",
            round(-float(val["logp"].sum(1).mean()), 6),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--season", choices=("oct", "fit"), default="oct")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    for seed in a.seeds:
        for arm in a.arms:
            train(arm, seed, a.season, a.device)
