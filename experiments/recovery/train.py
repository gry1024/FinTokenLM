"""A common autoregressive output space for seven different historical inputs.

Training does not read the scoring months or the recipients of any packet.
The last 12 rows of the ordinary next-step tape are targets only for this fit.
"""

from __future__ import annotations
import argparse
import sys
import time
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from innovation.conditional import Conditional
from language.model import Model, inputs
from language.stream import chunks, LENGTH, WARM
from language.tape import NS
from language.generate import STEPS
from study.calendar_training import SEEDS
from cohort.panel import periods, home, lexicon

ARMS = ("word", "base", "raw", "raw_word", "candle", "shape", "soft")
QUERIES = 32


class Branch(Conditional):
    """Use this fold's dictionary. The only future symbols are I, P and D."""

    def __init__(self, lex, arm):
        nn.Module.__init__(self)
        self.arm = arm
        self.body = Model(lex, arm)
        for seq in (self.body.heads, self.body.cond):
            del seq[-1]
        d = self.body.width
        self.lead = nn.Embedding(STEPS, d)
        self.start = nn.Parameter(torch.randn(d) * 0.2)
        self.init = nn.Linear(d, d)
        self.token = nn.ModuleList([nn.Embedding(k, d) for k in NS[:3]])
        self.rnn = nn.GRU(d, d, batch_first=True)
        self.out = nn.LayerNorm(d)
        self.residual = nn.Linear(d, d, bias=False)


def data(group, m, device):
    wd = home(group) / "walk" / m / "sequence" / "inputs"
    stamps = np.load(wd / "time.npy")
    tensors = {}
    for k in ("ids", "ac", "x", "k", "z", "y", "cal"):
        a = np.load(wd / (k + ".npy"), mmap_mode="r")
        tensors[k] = torch.tensor(
            a.reshape(-1, *a.shape[2:]), device=device, dtype=torch.long if k == "ids" else None
        )
    return stamps, tensors


def path(group, m, arm, seed):
    return home(group) / "recovery" / m / (arm + "-" + str(seed) + ".pt")


def read(panel, arm, seed):
    file = path(panel.group, panel.month, arm, seed)
    obj = torch.load(file, map_location="cpu", weights_only=True)
    net = Branch(panel.lex, arm)
    net.load_state_dict(obj["params"])
    return net.to(panel.ix.device).eval()


def starts(stamps, rng):
    """Trim each market block separately to keep all 13 labels in range."""
    span = stamps.shape[1]
    short = span - (STEPS - 1)
    base = chunks(stamps[:, :short], rng)
    local = base % short
    if np.max(local) + LENGTH - 1 + STEPS >= span:
        raise ValueError("target enters the next symbol's training series")
    return base + (base // short) * (STEPS - 1)


def fit(group, m, arm, seed, lex, stamps, tensors, device):
    file = path(group, m, arm, seed)
    if file.exists():
        return
    start = time.perf_counter()
    file.parent.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Branch(lex, arm).to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0025, weight_decay=0.025, betas=(0.9, 0.97), fused=device == "cuda"
    )
    keys = inputs(arm)
    offset = torch.arange(LENGTH, device=device)
    future = torch.arange(1, STEPS + 1, device=device)
    log = []
    for ep in range(8):
        mini = torch.as_tensor(starts(stamps, rng), device=device).split(24)
        terms = []
        for j, batch in enumerate(mini):
            phase = (ep + j / len(mini)) / 8
            opt.param_groups[0]["lr"] = (
                0.0024
                * min(1.0, (phase + 0.003) / 0.06)
                * (0.08 + 0.46 * (1 + math.cos(phase * math.pi)))
            )
            rows = batch[:, None] + offset
            d = {k: tensors[k][rows] for k in keys}
            select = torch.randperm(LENGTH - WARM, device=device)[:QUERIES] + WARM
            ix = rows[:, select].flatten()
            labels = tensors["ids"][ix[:, None] + future, :3]
            with torch.autocast(device_type=device, enabled=device == "cuda", dtype=torch.bfloat16):
                loss, report = net.objective(d, select, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
            terms.append(report)
        log.append(torch.stack(terms).mean(0).cpu().tolist())
    tmp = file.with_suffix(".working")
    torch.save(
        dict(
            arm=arm,
            seed=seed,
            month=m,
            epochs=8,
            queries=QUERIES,
            train_curve=log,
            params={k: v.detach().cpu() for k, v in net.state_dict().items()},
        ),
        tmp,
    )
    tmp.replace(file)
    print(
        "conditional",
        m,
        arm,
        seed,
        len(mini),
        np.round(log[-1], 3),
        round(time.perf_counter() - start, 2),
        flush=True,
    )


def train(group, m, arms, device):
    if all(path(group, m, a, s).is_file() for a in arms for s in SEEDS):
        return
    lex = lexicon(group, m)
    stamps, tensors = data(group, m, device)
    for seed in SEEDS:
        for arm in arms:
            fit(group, m, arm, seed, lex, stamps, tensors, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--groups", nargs="+", choices=("client", "early"), default=["client", "early"])
    p.add_argument("--months", nargs="+")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    with threadpool_limits(2):
        for g in args.groups:
            for m in args.months or periods(g):
                train(g, m, args.arms, args.device)
