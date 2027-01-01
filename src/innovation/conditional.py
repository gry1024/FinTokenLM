"""A common physical-symbol decoder for continuous and discrete prefixes.

Only the past encoder changes across arms. A 13-step GRU emits I,P,D with
within-step conditional heads, so no model ever sees a future W for this task.
All origins within a training chunk share a causal encoder call.
"""

from __future__ import annotations
import math, time, sys, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from engine.market import GATE, save
from engine.law import survival
from language.tape import NS
from language.lexicon import Lexicon
from language.fit import SEEDS
from language.model import hour_loss, mix
from language.stream import chunks, origins, mapping, cache, LENGTH, WARM
from language.generate import STEPS, aggregate
from innovation.fit import layout, neural, example
from innovation.teacher import DEST
from innovation.order import PATH


class Conditional(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.body = neural(arm, "cpu")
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

    def embed(self, ids):
        return sum(e(ids[..., j]) for j, e in enumerate(self.token)) * 0.33

    def forecast(self, h, scale, labels):
        lag = self.embed(labels[:, :-1, :])
        first = self.start.expand(len(h), 1, -1)
        x = torch.cat((first, lag), 1) + 0.20 * self.lead.weight[None, :, :]
        init = torch.tanh(self.init(h).float())[None, :, :]
        with torch.autocast(device_type=h.device.type, enabled=False):
            out, _ = self.rnn(x.float(), init)
        z = self.out(out + self.residual(h)[:, None, :])
        p = self.body.amplitude(z, scale[:, None])
        scores = [p.log()]
        for j, (cond, head) in enumerate(zip(self.body.cond, self.body.heads)):
            z = z + 0.65 * cond(labels[:, :, j])
            scores.append(F.log_softmax(head(z).float(), -1))
        pars = mix(self.body.hour(h).float(), scale, True)
        return scores, pars

    def objective(self, data, sel, future):
        h, _ = self.body.encoder(data)
        h = h[:, sel].reshape(-1, h.size(-1))
        scale = data["ac"][:, sel, self.body.scale].flatten()
        scores, pars = self.forecast(h, scale, future)
        costs = [F.nll_loss(p.flatten(0, -2), future[..., j].flatten()) for j, p in enumerate(scores)]
        hour = hour_loss(data["y"][:, sel, 0].flatten(), pars, self.body.offsets)
        return sum(costs) + hour, torch.stack([*costs, hour]).detach()

    @torch.inference_mode()
    def sample(self, h, scale, draws, rng, tables):
        b = len(h)
        random = torch.rand((STEPS, b * draws, 6), device=h.device, generator=rng)
        h = h.repeat_interleave(draws, dim=0)
        scale = scale.repeat_interleave(draws, dim=0)
        init = torch.tanh(self.init(h))[None, :, :]
        context = self.residual(h)
        x = self.start.expand(len(h), -1)
        codes = []
        values = []

        def draw(p, u):
            return (p.cumsum(-1) < u[:, None]).sum(-1).clamp_max(p.shape[-1] - 1)

        for k in range(STEPS):
            x = x + 0.20 * self.lead.weight[k]
            out, init = self.rnn(x[:, None, :], init)
            z = self.out(out[:, 0] + context)
            i = draw(self.body.amplitude(z, scale), random[k, :, 0])
            prior = [i]
            for j, (cond, head) in enumerate(zip(self.body.cond, self.body.heads)):
                z = z + 0.65 * cond(prior[-1])
                logits = head(z)
                if not j:
                    logits[:, 0] = torch.where(i == 0, logits[:, 0], -torch.inf)
                token = draw(logits.softmax(-1), random[k, :, j + 1])
                if j:
                    token = torch.where(i == 0, 3, token)
                prior.append(token)
            symbol = torch.stack(prior, -1)
            x = self.embed(symbol)
            codes.append(symbol)
            v, n, body = [a[prior[j], (random[k, :, j + 3] * 64).long()] for j, a in enumerate(tables)]
            values.append(torch.stack([v, v * body, n], -1))
        return torch.stack(codes, 1).reshape(b, draws, STEPS, 3), torch.stack(values, 1).reshape(
            b, draws, STEPS, 3
        )


def load(arm, season, device):
    t, s, data = example(arm, season, device)
    family, *_ = mapping(season)
    fc = cache(family)
    ids = np.load(fc / "ids.npy", mmap_mode="r")
    dates = np.load(fc / "time.npy", mmap_mode="r")
    j = np.searchsorted(dates[0], t[0, 0])
    n = t.shape[1]
    future = ids[:, j : j + n + 12, :3]
    assert future.shape[:2] == (len(s), n + 12)
    labels = torch.tensor(np.ascontiguousarray(future.reshape(-1, 3)), device=device, dtype=torch.long)
    return t, s, data, labels


def next_symbols(rows, width, labels, lag):
    # Padding by 12 end labels per market is present only in the target tensor.
    pos = rows + 12 * (rows // width)
    return labels[pos[:, None] + lag]


def file(arm, seed, season):
    return (DEST / "decoder" if season == "fit" else PATH / "decoder" / season) / f"{arm}-{seed}.pt"


def read(arm, seed, season, device):
    state = torch.load(file(arm, seed, season), map_location=device, weights_only=True)
    net = Conditional(arm).to(device)
    net.load_state_dict(state["params"])
    return net.eval()


def fit(arm, seed, season, device, epochs=8, nb=24, queries=32):
    path = file(arm, seed, season)
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print("begin decoder", arm, seed, season, flush=True)
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Conditional(arm).to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0025, weight_decay=0.025, betas=(0.9, 0.97), fused=device == "cuda"
    )
    stamps, _, data, labels = load(arm, season, device)
    lag = torch.arange(LENGTH, device=device)
    next_ids = torch.arange(1, STEPS + 1, device=device)
    for ep in range(epochs):
        mini = torch.as_tensor(chunks(stamps, rng), device=device).split(nb)
        total = []
        for j, starts in enumerate(mini):
            phase = (ep + j / len(mini)) / epochs
            opt.param_groups[0]["lr"] = (
                0.0024
                * min(1.0, (phase + 0.003) / 0.06)
                * (0.08 + 0.46 * (1 + math.cos(phase * math.pi)))
            )
            rows = starts[:, None] + lag
            d = {k: v[rows] for k, v in data.items()}
            sel = torch.randperm(LENGTH - WARM, device=device)[:queries] + WARM
            ix = rows[:, sel].flatten()
            future = next_symbols(ix, stamps.shape[1], labels, next_ids)
            with torch.autocast(device_type=device, enabled=device == "cuda", dtype=torch.bfloat16):
                loss, errors = net.objective(d, sel, future)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
            total.append(errors)
        avg = torch.stack(total).mean(0).cpu().numpy()
        print(arm, seed, ep + 1, avg.round(4), round(time.perf_counter() - t0, 2), flush=True)
    torch.save(
        dict(
            arm=arm,
            seed=seed,
            epochs=epochs,
            season=season,
            queries=queries,
            params={k: v.detach().cpu() for k, v in net.state_dict().items()},
        ),
        path,
    )


@torch.inference_mode()
def evaluate(arm, seed, season, device, draws=0, step=3600, batch=128):
    out = PATH / "decoder" / "results" / season / f"{arm}-{seed}-{draws}-{step}.npz"
    if out.exists():
        return
    net = read(arm, seed, "oct" if season == "nov" else "fit", device)
    t, symbols, raw, labels = load(arm, season, device)
    index = origins(t, step)
    width = t.shape[1]
    idx = torch.as_tensor(index, device=device)
    lag = torch.arange(1 - LENGTH, 1, device=device)
    steps = torch.arange(1, STEPS + 1, device=device)
    rng = torch.Generator(device=device).manual_seed(seed + 978)
    lex = Lexicon()
    tables = [
        torch.as_tensor(lex.d[k], device=device, dtype=torch.float32) for k in ("amp", "tempo", "body")
    ]
    output = []
    obs = []
    if draws:
        samples = np.empty((len(index), draws, 3), "f")
    for j, rows in enumerate(idx.split(batch)):
        d = {k: v[rows[:, None] + lag] for k, v in raw.items() if k not in ("y", "ac")}
        z, _ = net.body.encoder(d)
        h = z[:, -1]
        scale = raw["ac"][rows, net.body.scale]
        # The full path likelihood is evaluated conditionally; sampling does not use these labels.
        future = next_symbols(rows, width, labels, steps)
        p, pars = net.forecast(h, scale, future)
        logp = torch.stack([v.gather(-1, future[..., k, None])[..., 0] for k, v in enumerate(p)], -1)
        obs.append(logp)
        output.append(pars)
        if draws:
            _, blocks = net.sample(h, scale, draws, rng, tables)
            samples[j * batch : j * batch + len(rows)] = aggregate(blocks).cpu().numpy()
    data = dict(
        logp=torch.cat(obs).cpu().numpy(),
        pars=torch.cat(output).cpu().numpy(),
        y=raw["y"][idx].cpu().numpy(),
        t=t[0, index[: len(index) // len(symbols)]],
        assets=np.array(symbols),
    )
    brier = lambda p: round(float(((p - (data["y"][:, 0] > GATE)) ** 2).mean()), 7)
    scores = [
        arm,
        seed,
        "Brier",
        brier(survival(data["pars"], np.log(GATE))),
        "per_step",
        round(float(-data["logp"].sum(-1).mean()), 5),
    ]
    if draws:
        data["samples"] = samples
        scores += ["Brier(AR)", brier((samples[..., 0] > GATE).mean(1))]
    print("result", *scores, flush=True)
    save(out, **data)


if __name__ == "__main__":
    opt = argparse.ArgumentParser()
    opt.add_argument("arms", nargs="+")
    opt.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    opt.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    opt.add_argument("--season", default="oct", choices=["oct", "fit", "blind"])
    opt.add_argument("--draws", default=0, type=int)
    opt.add_argument("--evaluate", action="store_true")
    opt.add_argument("--step", default=3600, type=int)
    a = opt.parse_args()
    torch.set_num_threads(2)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    for seed in a.seeds:
        for arm in a.arms:
            if a.season != "blind" and not a.evaluate:
                fit(arm, seed, a.season, a.device)
            if a.season != "fit":
                evaluate(arm, seed, "nov" if a.season == "oct" else "blind", a.device, a.draws, a.step)
