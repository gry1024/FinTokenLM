"""Two missing corners of the objective factorial and three additional X seeds.

This module does not load the evaluated months from the trading archive for
training. Each fold uses its original immutable lexicon and inputs.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
import argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from engine.market import CACHE, GATE
from cohort.observations import Panel
from cohort.panel import home, lexicon, periods, store
from cohort.forecast import when_direct
from study.comparison_train import fit_model
from study.calendar_training import SEEDS
from language.stream import WARM
from language.model import Model, hour_loss, inputs

ARMS = ("word", "base", "raw", "raw_word")
SPECIAL = (631, 907, 1129)
JOBS = ("repeat",) + tuple(k + "_" + a for k in ("detached", "heavy") for a in ARMS)


def architecture(job, seed):
    if job == "repeat":
        return "raw", SPECIAL[SEEDS.index(seed)]
    return job.split("_", 1)[1], seed


def weight(group, m, job, seed):
    return home(group) / "opinion" / m / f"{job}-{seed}.pt"


def matrix(group, m, device):
    folder = home(group) / "walk" / m / "sequence" / "inputs"
    data = {}
    for k in ("ids", "ac", "cal", "x", "y"):
        a = np.load(folder / (k + ".npy"), mmap_mode="r")
        data[k] = torch.tensor(
            a.reshape(-1, *a.shape[2:]), dtype=torch.long if k == "ids" else None, device=device
        )
    return np.load(folder / "time.npy"), data


def detached(model, data, labels):
    h, _ = model.encoder(data)
    y = labels[:, WARM:]
    logits, theta = model.read(h[:, WARM:], data["ac"][:, WARM:, model.scale], y)
    costs = [F.nll_loss(x.flatten(0, -2), y[..., j].flatten()) for j, x in enumerate(logits[:3])]
    auxiliary = hour_loss(data["y"][:, WARM:, 0], theta, model.offsets)
    return sum(costs) + auxiliary, torch.stack([*costs, auxiliary]).detach()


def heavy(model, data, labels):
    return model.objective(data, labels, WARM, 1.5)


def learn(group, m, device, arms):
    lex = lexicon(group, m)
    time_index = None
    for job in arms:
        for base_seed in SEEDS:
            arm, seed = architecture(job, base_seed)
            file = weight(group, m, job, seed)
            if file.exists():
                continue
            file.parent.mkdir(exist_ok=True, parents=True)
            if time_index is None:
                time_index, mats = matrix(group, m, device)
            start = time.perf_counter()
            torch.manual_seed(seed)
            net = Model(lex, arm).to(device)
            part = {k: mats[k] for k in inputs(arm)}
            goal = None if job == "repeat" else detached if job.startswith("detached_") else heavy
            fit_model(net, seed, time_index, part, device, loss=goal)
            cpu = {k: x.detach().cpu() for k, x in net.state_dict().items()}
            tmp = file.with_suffix(".tmp")
            torch.save(dict(period=m, arm=arm, seed=seed, job=job, params=cpu), tmp)
            tmp.replace(file)
            print("learn", group, m, job, seed, round(time.perf_counter() - start, 2), flush=True)
            del net, part


def load(panel, job, base_seed):
    arm, seed = architecture(job, base_seed)
    net = Model(panel.lex, arm)
    file = weight(panel.group, panel.month, job, seed)
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True)["params"])
    return net.to(panel.ix.device).eval(), {k: panel.data[k] for k in inputs(arm) if k != "y"}


def predict(group, m, device, arms):
    frame = None
    for job in arms:
        file = store(group) / m / ("opinion_" + job + ".npz")
        if file.exists():
            continue
        if frame is None:
            frame = Panel(group, m).sequence(device)
        start = time.perf_counter()
        stats = when_direct(frame, job, load)
        out = {k + "__" + job: stats[k] for k in ("p", "ipd", "seeds", "tail", "crps")}
        out["y"] = frame.truth[:, 0].astype(float) / GATE
        frame.dump("opinion_" + job, out)
        print("predict", group, m, job, len(frame.ix), round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--only", nargs="+", choices=JOBS)
    p.add_argument("--stage", choices=("train", "test", "both"), default="both")
    p.add_argument("--folds", type=int)
    args = p.parse_args()
    with threadpool_limits(2):
        batches = [args.only] if args.only else [["repeat"], JOBS[1:]]
        for arms in batches:
            for group in ("client", "early"):
                for m in periods(group)[: args.folds]:
                    if args.stage != "test":
                        learn(group, m, args.device, arms)
                    if args.stage != "train":
                        for role in ("client", "cohort") if group == "client" else ("early",):
                            predict(role, m, args.device, arms)
