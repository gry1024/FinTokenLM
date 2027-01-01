"""Issue all recovery distributions from history, then attach observed checkpoints.

Only the visible risk condition determines inclusion. Each seed and method uses
the same order of forecasts within a given generator. The sampled origins differ
from the original hour-wide study, so this is a new Monte Carlo draw.
"""

from __future__ import annotations
import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from engine.market import GATE, save
from engine.codec import predicted_cdf
from language.generate import Generator, STEPS
from language.tape import clock
from language.model import inputs, mix
from language.stream import LENGTH
from cohort.observations import Panel
from cohort.panel import periods, store
from cohort.forecast import load, SEEDS
from scenario.weights import projection
from study.generative import crps
from recovery import horizon as hz
from recovery.train import ARMS, read


def directory(group, m):
    return store(group) / m / "recovery"


def public_frame(panel):
    """Visible state and independent targets, concatenated in the same order as Panel.ix."""
    grids = [hz.frame(raw, idx) for _, raw, idx, _ in panel.observations]
    known, slow, future = (np.concatenate(v) for v in zip(*grids))
    use = np.linalg.norm(known, axis=1) > 1.0
    h, b = known[use], slow[use]
    return use, h, b, future[use]


def labels(panel, use, h, b, future):
    prior, table, n = hz.fit(panel.group, panel.month)
    past = hz.floor(h)
    lower, _ = hz.features(h, b)
    actual, d = hz.high_marks(past, future)
    flags = hz.baselines(prior, table, h, b)
    path = directory(panel.group, panel.month) / "observations.npz"
    save(
        path,
        assets=np.array(panel.assets),
        t=panel.t[panel.r[use]],
        asset=panel.c[use],
        high=h,
        short=b,
        known=past,
        lower=lower,
        observed=future,
        d=d,
        actual=actual,
        y=np.linalg.norm(future[:, 1:], axis=1),
        prior_n=n,
        **flags,
    )


@torch.inference_mode()
def pathways(panel, rows, arm, seed, original, draws=128):
    device = panel.ix.device
    index = panel.ix[rows]
    lag = torch.arange(1 - LENGTH, 1, device=device)
    if original:
        model, values = load(panel, arm, seed)
        generator = Generator(model, panel.lex, seed=9127 + seed)
        stamps = torch.as_tensor(
            clock(panel.when[rows, None] + np.arange(1, STEPS + 1) * 300), device=device
        )
    else:
        net = read(panel, arm, seed)
        model = net.body
        rng = torch.Generator(device=device).manual_seed(12350 + seed)
        tables = [
            torch.as_tensor(panel.lex.d[k], device=device, dtype=torch.float32)
            for k in ("amp", "tempo", "body")
        ]
        values = panel.data
    vols = []
    params = []
    for j in range(0, len(rows), 64):
        ix = index[j : j + 64]
        sub = ix[:, None] + lag
        data = {k: values[k][sub] for k in inputs(arm) if k not in ("ac", "y")}
        state, _ = model.encoder(data)
        h = state[:, -1, :]
        size = values["ac"][ix, model.scale]
        theta = mix(model.hour(h).float(), size, True)
        params.append(theta.cpu().numpy())
        if original:
            _, blocks = generator.sample(data, stamps[j : j + 64], draws)
        else:
            _, blocks = net.sample(h, size, draws, rng, tables)
        vols.append(blocks[..., 0].contiguous().cpu().numpy())
    return np.concatenate(vols) / GATE, np.concatenate(params)


def distributions(panel, use, h, arm, original):
    rows = np.flatnonzero(use)
    series = [pathways(panel, rows, arm, s, original) for s in SEEDS]
    widths = np.concatenate([v[0] for v in series], axis=1)
    density = predicted_cdf(np.stack([v[1] for v in series]))
    past = hz.floor(h)
    pieces = []
    # Chunk the checkpoint computation to keep even the busiest fold small.
    for j in range(0, len(h), 384):
        sl = slice(j, j + 384)
        vols = widths[sl]
        active, last = hz.high_marks(past[sl], vols)
        x = np.linalg.norm(vols[:, :, 1:], axis=-1)
        _, _, weight = projection(x, density[sl])
        blended = 0.5 * (weight + 1 / x.shape[1])
        pieces.append(
            dict(
                curve=hz.frequencies(last),
                rates=active.mean(axis=1),
                guided=hz.frequencies(last, blended),
                guided_rates=(active * blended[:, :, None]).sum(1),
                p90=np.quantile(x, 0.9, axis=1),
                endpoint=x,
                maximum=x.max(axis=1),
            )
        )
    return {k: np.concatenate([r[k] for r in pieces]) for k in pieces[0]}


def predict(group, m, device, scheme):
    out = directory(group, m)
    names = (["v1_word", "v1_base"] if scheme in ("both", "v1") else []) + (
        ["gru_" + k for k in ARMS] if scheme in ("both", "gru") else []
    )
    if scheme == "physical":
        names = []
    requested = [k for k in names if not (out / (k + ".npz")).is_file()]
    if not requested and (out / "observations.npz").exists():
        return
    panel = Panel(group, m)
    use, h, b, future = public_frame(panel)
    if not (out / "observations.npz").exists():
        labels(panel, use, h, b, future)
        print("outcomes", group, m, len(h), flush=True)
    if not requested or not len(h):
        return
    panel.sequence(device, light=scheme == "v1")
    observed = np.linalg.norm(future[:, 1:], axis=1)
    if not np.allclose(panel.truth[use, 0] / GATE, observed, atol=1.0e-5):
        raise ValueError("bad index in five-minute histories")
    for name in requested:
        tic = time.perf_counter()
        typ, arm = name.split("_", 1)
        result = distributions(panel, use, h, arm, typ == "v1")
        x = result.pop("endpoint")
        result["crps"] = crps(x, observed)
        result["tail"] = crps(x.clip(1), observed.clip(1))
        save(out / (name + ".npz"), **result)
        print(group, m, name, len(h), round(time.perf_counter() - tic, 2), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("scheme", choices=["physical", "v1", "gru", "both"])
    a.add_argument(
        "--groups",
        nargs="+",
        choices=["client", "cohort", "early"],
        default=["client", "cohort", "early"],
    )
    a.add_argument("--months", nargs="+")
    a.add_argument("--device", default="cuda")
    p = a.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        for g in p.groups:
            for m in p.months or periods(g):
                predict(g, m, p.device, p.scheme)
