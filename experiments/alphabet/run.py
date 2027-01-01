"""Comparing bare identifiers. Do not use centroid features or an auxiliary W label."""

from __future__ import annotations
from pathlib import Path
import sys, time, argparse, subprocess

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from alphabet.teacher import DIR, ORIGIN, ARMS, fold, read_student, make_codes, GROUPS
from meaning.revision.obtain import months, info, path
from meaning.revision.learn import load_fit
from engine.market import save, GATE
from cohort import panel
from language.model import Model, hour_loss
from language.stream import WARM
from study.comparison_train import fit_model
from study.calendar_training import SEEDS

OLD = {
    "full": "word",
    "plain": "base",
    "continuous": "raw",
    "minute": "candle",
    "append": "raw_word",
    "morph": "shape",
}


def loss(net, batch, target):
    hidden, _ = net.encoder(batch)
    logits, params = net.read(hidden[:, WARM:], batch["ac"][:, WARM:, net.scale], target[:, WARM:, :3])
    terms = [
        F.nll_loss(logit.flatten(0, -2), target[:, WARM:, j].flatten())
        for j, logit in enumerate(logits[:3])
    ]
    return sum(terms) + hour_loss(batch["y"][:, WARM:, 0], params, net.offsets), None


def model(lex, arm, seed, device):
    torch.manual_seed(seed)
    direct = arm.startswith("X")
    net = Model(lex, "raw" if direct else "base")
    if arm not in ("T0", "X"):
        net.extra = "permute"  # branch with separately supplied current input ID
        net.book.copy_(torch.eye(32, 66) * np.sqrt(66))
    return net.to(device)


def select(data, arm):
    out = {k: data[k] for k in ("ids", "ac", "cal")}
    if arm.startswith("X"):
        out["x"] = data["x"]
    if arm not in ("T0", "X"):
        key = arm[-1]
        if key in ("W", "S"):
            out["stale"] = data["ids"][:, 3 if key == "W" else 4]
        else:
            out["stale"] = data[key]
    return out


def fit(g, m, device):
    out = DIR / m
    if all((out / f"{a}-{s}.pt").is_file() for s in SEEDS for a in ARMS):
        return
    lex = panel.lexicon(ORIGIN[g], m)
    src = fold(g, m) / "inputs"
    ts = np.load(src / "time.npy")
    data = {}
    for k in ("x", "ids", "ac", "cal", "y"):
        arr = np.load(src / (k + ".npy"))
        data[k] = torch.as_tensor(
            arr.reshape(-1, *arr.shape[2:]), device=device, dtype=torch.long if k == "ids" else None
        )
    with np.load(out / "extra.npz") as f:
        for k, arr in f.items():
            data[k] = torch.as_tensor(arr, device=device, dtype=torch.long)
    for seed in SEEDS:
        for a in ARMS:
            target = out / f"{a}-{seed}.pt"
            if target.exists():
                continue
            tic = time.monotonic()
            net = model(lex, a, seed, device)
            fit_model(net, seed, ts, dict(select(data, a), y=data["y"]), device, loss=loss)
            tmp = target.with_suffix(".part")
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, tmp)
            tmp.replace(target)
            print("trained", m, seed, a, round(time.monotonic() - tic, 2), flush=True)


def score(g, m, device):
    dest = DIR / m / "scores.npz"
    if dest.exists():
        return
    from cohort import observations
    from cohort.forecast import when_direct

    tic = time.monotonic()
    names = info(path(g))["assets"]
    models = load_fit(m)
    student = read_student(m)
    observations.test_names = lambda _: names
    sample = observations.Panel(
        ORIGIN[g], m, source=lambda symbol: panel.retrieve("revision-" + g, symbol, m)
    )

    def extra(p, sym, raw, sub, x, k, a, c, sel):
        # Index the full original tape so that the first recorded word has full context.
        indices = np.arange(len(raw[1]))[sub][sel]
        return make_codes(raw, indices, p.lex, p.specs, models, student)

    sample.sequence(device, extra)

    def member(p, arm, seed):
        net = model(p.lex, arm, seed, device)
        net.load_state_dict(
            torch.load(DIR / m / f"{arm}-{seed}.pt", map_location=device, weights_only=True)
        )
        return net.eval(), select(p.data, arm)

    ix = sample.ix.cpu().numpy()
    order = np.lexsort((sample.c, sample.when))
    previous = []
    for name, raw, j, clock in sample.observations:
        b, _, u = raw
        previous.append(np.linalg.norm(b[j[:, None] + np.arange(-11, 1), 11], axis=1) / (u[0] * GATE))
    out = dict(
        t=sample.when,
        asset=sample.c.astype("u1"),
        previous=np.concatenate(previous),
        truth=sample.truth[:, 0].astype(float) / GATE,
    )
    for code in ("C", "D", "V", "E", "R"):
        out[code] = sample.data[code][ix].cpu().numpy().astype("u1")
    for arm in (*ARMS, *OLD):
        buf = when_direct(sample, arm, member) if arm in ARMS else when_direct(sample, OLD[arm])
        for k in ("p", "seeds", "ipd", "tail", "crps"):
            out[k + "__" + arm] = buf[k].astype("f")
        print("read", m, arm, len(ix), round(time.monotonic() - tic, 2), flush=True)
    save(dest, **{k: v[order] for k, v in out.items()})


def run(a):
    if a.attempts > 1:
        command = [sys.executable, "-Bu", __file__, a.task, "--device", a.device, "--groups", *a.groups]
        if a.months:
            command += ["--months", *a.months]
        for j in range(a.attempts):
            p = subprocess.run(command)
            if p.returncode == 0:
                return
            if j + 1 == a.attempts:
                p.check_returncode()
        return
    torch.set_num_threads(2)
    if a.device == "cuda" and a.task == "fit":
        torch.set_float32_matmul_precision("high")
    with threadpool_limits(2):
        for g in a.groups:
            for m in months(g)[4:]:
                if a.months and m not in a.months:
                    continue
                (fit if a.task == "fit" else score)(g, m, a.device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("fit", "score"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--groups", nargs="+", default=GROUPS, choices=GROUPS)
    parser.add_argument("--months", nargs="+")
    parser.add_argument("--attempts", type=int, default=1)
    run(parser.parse_args())
