"""Generate two complete rolling years of scenarios (client and sender).
No evaluation label enters sample(). Draws from a seed use the same stream
for both ablations. Keep model outputs so aggregation can be rerun on CPU.
"""

from __future__ import annotations
from pathlib import Path
from time import perf_counter
import sys, argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
import torch
from engine.market import CACHE, GATE, save
from language.stream import origins, LENGTH
from language.lexicon import Lexicon
from language.model import Model
from language.tape import clock
from language.generate import STEPS, Generator, aggregate
from study.calendar_training import SEEDS, folder
from study.calendar_score import tensors, SAVE
from study.generative import evaluate, SEEDS as SAMPLE_SEEDS
from exp.window import PERIODS

DRAWS = 128


@torch.inference_mode()
def generate(period, role, device="cuda", batch=64):
    dest = SAVE / period / (role + "-ar.npz")
    if dest.exists():
        return
    start = perf_counter()
    lex = Lexicon(folder(period) / "lexicon.npz")
    stamps, syms, raw = tensors(period, role, lex, device)
    pos = origins(stamps)
    t = stamps.ravel()[pos]
    n = len(syms)

    def panel(x):
        return x.reshape(n, -1, *x.shape[1:]).swapaxes(0, 1)

    ix = torch.tensor(pos, device=device)
    when = torch.as_tensor(clock(t[:, None] + np.arange(1, STEPS + 1) * 300), device=device)
    lag = torch.arange(1 - LENGTH, 1, device=device)
    y = raw["y"][ix].cpu().numpy()
    amps = torch.as_tensor(lex.amp, device=device)
    history = amps[raw["ids"][ix[:, None] + lag[-12:], 0]]
    result = dict(
        t=t[: len(t) // n],
        assets=np.asarray(syms),
        actual=panel(y),
        past_i=panel((history.norm(dim=1) / GATE).cpu().numpy()),
    )
    source = CACHE / "scenarios" / period
    for arm in ("word", "base"):
        paths = []
        for seed in SEEDS:
            file = source / f"{role}-{arm}-{seed}.npy"
            if not file.exists():
                net = Model(lex, arm).to(device)
                state = torch.load(
                    folder(period) / f"{arm}-{seed}.pt", map_location=device, weights_only=True
                )
                net.load_state_dict(state["params"])
                rng = Generator(net, lex, 9127 + seed)
                samples = np.empty((len(t), DRAWS, 3), dtype="f")
                for j in range(0, len(t), batch):
                    k = slice(j, j + batch)
                    zz = ix[k, None] + lag
                    data = {key: raw[key][zz] for key in ("ids", "cal")}
                    _, blocks = rng.sample(data, when[k], draws=DRAWS)
                    samples[k] = aggregate(blocks).cpu().numpy()
                source.mkdir(parents=True, exist_ok=True)
                temp = file.with_suffix(".working.npy")
                np.save(temp, samples)
                temp.replace(file)
                print(period, role, arm, seed, "elapsed", round(perf_counter() - start, 2), flush=True)
                del samples, rng
            paths.append(np.load(file, mmap_mode="r"))
        scores = {}
        for j in range(0, len(t), 1024):
            k = slice(j, j + 1024)
            sample = np.concatenate([part[k] for part in paths], axis=1)
            metrics = evaluate(sample, y[k])
            for name, z in metrics.items():
                scores.setdefault(name, []).append(z)
        for name, parts in scores.items():
            result[arm + "_" + name] = panel(np.concatenate(parts)).astype("f")
        for seed, sample in zip(SEEDS, paths):
            individual = evaluate(sample, y)
            for name in ("brier", "vol_crps", "tail", "count_crps"):
                result[f"{arm}_{seed}_{name}"] = panel(individual[name]).astype("f")
    save(dest, **result)
    print("completed", period, role, len(t), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("periods", nargs="*")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--roles", nargs="+", default=["client", "sender"])
    a = p.parse_args()
    torch.set_num_threads(2)
    for role in a.roles:
        for period in a.periods or PERIODS:
            generate(period, role, a.device)
