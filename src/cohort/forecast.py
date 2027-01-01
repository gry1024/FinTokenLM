"""Direct, conditional-symbol and free-rollout scores on ragged out-of-market panels."""

from __future__ import annotations
import sys, argparse, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from threadpoolctl import threadpool_limits
import torch
import numpy as np
from language.model import Model
from language.generate import Generator, STEPS, aggregate
from language.stream import LENGTH
from language.tape import clock
from study.calendar_training import ARMS, SEEDS
from study.stats import scores
from study.generative import evaluate
from study.sequence import next_loss
from study.comparison_train import KINDS, model_for
from engine.codec import predicted_cdf, AT
from engine.law import survival
from engine.market import CACHE, GATE
from cohort.panel import periods, store
from cohort.observations import Panel, extra_scalars


def load(panel, arm, seed):
    m = panel.month
    root = panel.home
    device = panel.ix.device
    raw = panel.data
    if arm in ARMS:
        model = Model(panel.lex, arm)
        file = root / "walk" / m / "sequence" / f"{arm}-{seed}.pt"
        data = {k: raw[k] for k in ("ids", "cal", "ac")}
        if model.xkey:
            data[model.xkey] = raw[model.xkey]
        if model.extra == "z":
            data["z"] = raw["z"]
    elif arm in KINDS:
        model = model_for(panel.lex, panel.specs[arm]["book"], seed, "cpu")
        file = root / "same_price" / m / f"{arm}-{seed}.pt"
        data = dict(ids=raw["ids"], cal=raw["cal"], stale=raw[arm], ac=raw["ac"])
    else:
        raise KeyError(arm)
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True)["params"])
    return model.to(device).eval(), data


@torch.inference_mode()
def one_step(net, data, index, target, batch=192):
    terms = []
    parms = []
    lag = torch.arange(1 - LENGTH, 1, device=index.device)
    for ix in index.split(batch):
        rows = ix[:, None] + lag
        x = {k: v[rows] for k, v in data.items() if k != "ac"}
        history, _ = net.encoder(x)
        prefix = target[ix + 1, :4]
        logp, theta = net.read(history[:, -1], data["ac"][ix, net.scale], prefix)
        terms.append(
            torch.stack([p.gather(1, prefix[:, i, None])[:, 0] for i, p in enumerate(logp)], -1)
        )
        parms.append(theta)
    return torch.cat(terms).cpu().numpy(), torch.cat(parms).cpu().numpy()


def when_direct(panel, arm, reader=load):
    lik = []
    param = []
    for seed in SEEDS:
        net, values = reader(panel, arm, seed)
        stat, theta = one_step(net, values, panel.ix, panel.data["ids"])
        lik.append(stat)
        param.append(theta)
    factors = next_loss(np.stack(lik))
    params = np.stack(param)
    law = predicted_cdf(params)
    y = panel.truth[:, 0].astype(float) / GATE
    q = scores(law, y)
    out = dict(
        p=law[:, AT],
        ipd=factors[:, :3].sum(1),
        strength=factors[:, 0],
        rhythm=factors[:, 1],
        motion=factors[:, 2],
        seeds=survival(params, np.log(GATE)).T,
        **q,
    )
    if reader is load and arm in ("word", "base"):
        out["params"] = params.transpose(1, 0, 2)
    return out


@torch.inference_mode()
def rollout(panel, arm, draws=128, batch=64):
    clocktime = torch.as_tensor(
        clock(panel.when[:, None] + np.arange(1, STEPS + 1) * 300), device=panel.ix.device
    )
    lag = torch.arange(1 - LENGTH, 1, device=panel.ix.device)
    pieces = []
    for seed in SEEDS:
        file = panel.folder / "paths" / f"{arm}-{seed}-{draws}.npy"
        if not file.exists():
            net, d = load(panel, arm, seed)
            g = Generator(net, panel.lex, 9127 + seed)
            file.parent.mkdir(parents=True, exist_ok=True)
            tmp = file.with_suffix(".part.npy")
            samples = np.lib.format.open_memmap(tmp, mode="w+", dtype="f", shape=(panel.n, draws, 3))
            for j in range(0, panel.n, batch):
                sel = slice(j, j + batch)
                rows = panel.ix[sel, None] + lag
                data = {k: d[k][rows] for k in ("ids", "cal")}
                _, blocks = g.sample(data, clocktime[sel], draws=draws)
                samples[sel] = aggregate(blocks).cpu().numpy()
            samples.flush()
            del samples
            tmp.replace(file)
            print("generated", panel.month, arm, seed, panel.n, flush=True)
        pieces.append(np.load(file, mmap_mode="r"))
    out = {}
    for j in range(0, panel.n, 1024):
        ix = slice(j, j + 1024)
        y = panel.truth[ix]
        parts = [v[ix] for v in pieces]
        metrics = evaluate(np.concatenate(parts, axis=1), y)
        by_seed = np.stack([evaluate(v, y)["vol_crps"] for v in parts], axis=-1)
        metrics["seed_crps"] = by_seed
        for k, v in metrics.items():
            out.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


def run(group, m, device, kind):
    target = store(group) / m / (kind + ".npz")
    if target.is_file():
        return
    start = time.perf_counter()
    panel = Panel(group, m)
    if kind == "context":
        panel.simple()
    else:
        if kind == "future":
            from development.residual import extra, member, VARIANTS

            panel.sequence(device, extra)
            arms = VARIANTS
            reader = member
        else:
            panel.sequence(
                device, extra_scalars if kind == "same" else None, light=kind in ("same", "ar")
            )
            arms = {"v1": ARMS, "same": KINDS, "ar": ("word", "base")}[kind]
            reader = load
        out = dict(y=panel.truth[:, 0].astype(float) / GATE)
        if kind == "v1":
            out["actual"] = panel.truth
        for arm in arms:
            if kind == "ar":
                values = rollout(panel, arm)
            else:
                values = when_direct(panel, arm, reader)
            out.update({k + "__" + arm: v for k, v in values.items()})
        panel.dump(kind, out)
    print(group, m, kind, "n", panel.n, "s", round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=("cohort", "early", "client"))
    p.add_argument("tasks", nargs="+", choices=("context", "v1", "same", "ar", "future"))
    p.add_argument("--months", nargs="+")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        for m in a.months or periods(a.group):
            for task in a.tasks:
                run(a.group, m, a.device, task)
