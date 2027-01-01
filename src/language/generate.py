"""Draw *unconditioned* future symbols; no realized intrahour observations at any step.

Each branch carries its own generated KV state, and all branches at an origin
share the same real prefix. The first generated block consumes the buffer.
"""

from __future__ import annotations
from pathlib import Path
from time import perf_counter
import sys, math, argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import torch
import numpy as np
from engine.market import save, GATE
from language.stream import origins, LENGTH
from language.lexicon import Lexicon
from language.tape import clock, PATH
from language.fit import device_data, read, ckpt, stem

STEPS = 13


def attention(layer, x, angle, past, branch):
    b, s, d = x.shape
    q, k, v = layer.qkv(layer.a(x)).view(b, s, 3, layer.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
    sine, cosine = angle

    def rotate(h):
        a, z = h.chunk(2, -1)
        return torch.cat((a * cosine - z * sine, z * cosine + a * sine), dim=-1)

    q = rotate(q) / math.sqrt(q.shape[-1])
    k = rotate(k).unsqueeze(3)
    v = v.unsqueeze(3)
    if branch is not None:
        k = torch.cat((branch[0], k), dim=3)
        v = torch.cat((branch[1], v), dim=3)
    real = q @ past[0].transpose(-1, -2)
    sim = (q[:, :, :, None, :] * k).sum(-1)
    w = torch.softmax(torch.cat((real, sim), -1), -1)
    j = real.shape[-1]
    buf = w[:, :, :, :j] @ past[1] + (w[:, :, :, j:, None] * v).sum(-2)
    x = x + layer.proj(buf.transpose(1, 2).reshape(b, s, d))
    return x + layer.ff(layer.b(x)), (k, v)


def update(model, ids, calendar, step, prefix, trail):
    b, s, _ = ids.shape
    context = model.book[ids[..., 3]] if model.extra == "hard" else calendar.new_zeros((b, s, 66))
    h = model.inputs(
        torch.cat((calendar.new_zeros((b, s, 64)), context, calendar[:, None, :].expand(-1, s, -1)), -1)
    )
    for j, embed in enumerate(model.prefix):
        h = h + 0.33 * embed(ids[..., j])
    h = model.in_layer(h)
    m = step + prefix[0][0].shape[2]
    angle = (model.sine[m], model.cosine[m])
    result = []
    for j, block in enumerate(model.blocks):
        h, z = attention(block, h, angle, prefix[j], trail[j])
        result.append(z)
    return model.out(h), result


def generate_token(model, h, scale, rand):
    # Four discrete factors in chronological order inside each generated word.
    def draw(p, u):
        return (p.cumsum(-1) < u.unsqueeze(-1)).sum(-1).clamp_max(p.shape[-1] - 1)

    intensity = draw(model.amplitude(h, scale), rand[..., 0])
    codes = [intensity]
    for j, (embed, head) in enumerate(zip(model.cond, model.heads)):
        h = h + 0.65 * embed(codes[-1])
        logits = head(h)
        if j == 0:
            # Nonzero price variation requires a transaction.
            logits[..., 0] = torch.where(intensity != 0, -torch.inf, logits[..., 0])
        ix = draw(logits.softmax(-1), rand[..., j + 1])
        if j == 1:
            ix = torch.where(intensity == 0, 3, ix)
        codes.append(ix)
    return torch.stack(codes, -1)


class Generator:
    def __init__(self, model, lex, seed=13579):
        if model.arm not in ("word", "base"):
            raise ValueError("only models with fully decodable inputs can roll out")
        self.model = model.eval()
        self.device = model.amp.device
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        self.tables = [
            torch.tensor(lex.d[k], device=self.device, dtype=torch.float32)
            for k in ("amp", "tempo", "body")
        ]

    @torch.inference_mode()
    def sample(self, inputs, next_clock, draws=128):
        """Inputs contain historical IDs and clock only, followed by public future clock."""
        h, prefix = self.model.encoder(inputs)
        h = h[:, -1, None, :].expand(-1, draws, -1)
        batch = h.shape[0]
        rand = torch.rand((STEPS, batch, draws, 7), device=self.device, generator=self.rng)
        squared = self.model.amp[inputs["ids"][:, -72:, 0]].square()
        past = squared[:, None, :].expand(-1, draws, -1)
        trail = [None] * len(prefix)
        codes = []
        for r in range(STEPS):
            short = past[:, :, -12:].mean(-1).clamp_min(0.03**2)
            long = past[:, :, -72:].mean(-1).clamp_min(0.03**2)
            scale = short**0.35 * long**0.15
            ids = generate_token(self.model, h, scale, rand[r])
            codes.append(ids)
            if r + 1 == STEPS:
                break
            past = torch.cat((past[:, :, 1:], self.model.amp[ids[..., 0], None].square()), -1)
            h, trail = update(self.model, ids, next_clock[:, r], r, prefix, trail)
        ids = torch.stack(codes, dim=-2)
        q = (rand[:, :, :, 4:] * 64).long().permute(1, 2, 0, 3)
        v, pace, body = [m[ids[..., j], q[..., j]] for j, m in enumerate(self.tables)]
        blocks = torch.stack((v, v * body, pace), dim=-1)
        return ids, blocks


def aggregate(blocks):
    future = blocks[..., 1:, :]
    return torch.stack(
        [
            torch.linalg.vector_norm(future[..., 0], dim=-1),
            future[..., 1].sum(-1),
            future[..., 2].mean(-1),
        ],
        -1,
    )


def experiment(arm, seed, season, device, period, draws, batch, aux=1.0):
    train = "oct" if season == "nov" else "fit"
    tag = f"{stem(arm, seed, aux)}-{season}-{period}-{draws}"
    dump = PATH / "generated" / (tag + ".npz")
    if dump.is_file():
        print("exists", tag, flush=True)
        return
    net = read(ckpt(arm, train, seed, aux), device)
    times, sym, raw = device_data(season, arm, device)
    ids = origins(times, period)
    t = times.ravel()[ids]
    when = clock(t[:, None] + np.arange(1, STEPS + 1) * 300)
    rand = Generator(net, Lexicon(), 9127 + seed)
    y = raw["y"][ids].cpu().numpy()
    samples = np.empty((len(t), draws, 3), "f")
    word_prob = np.empty((len(t), STEPS), "f")
    step_q = np.empty((len(t), STEPS, 3), "f")
    print("rollout", tag, len(t), "origins", draws, "branches", flush=True)
    now = perf_counter()
    lag = torch.arange(1 - LENGTH, 1, device=device)
    # The last origin for cumulative validation needs twelve extra *labels* for diagnostics only.
    # Read from the complete input tape. No future ID is passed into the generator.
    from language.stream import cache, mapping

    folder = cache(mapping(season)[0])
    full = np.load(folder / "ids.npy", mmap_mode="r")
    stamps = np.load(folder / "time.npy", mmap_mode="r")
    stamp = np.searchsorted(stamps[0], t)
    tok = full[
        (np.arange(len(t)) // (len(t) // len(sym)))[:, None], stamp[:, None] + np.arange(1, 14), 3
    ]
    for j in range(0, len(t), batch):
        a = slice(j, j + batch)
        ix = torch.as_tensor(ids[a], device=device)
        z = ix[:, None] + lag
        data = {k: raw[k][z] for k in ("ids", "cal")}
        words, values = rand.sample(data, torch.tensor(when[a], device=device), draws=draws)
        out = aggregate(values)
        samples[a] = out.cpu().numpy()
        observed = torch.tensor(tok[a], device=device)
        word_prob[a] = (words[..., 3] == observed[:, None, :]).float().mean(1).cpu().numpy()
        v = values[..., 0]
        step_q[a] = (
            torch.quantile(v, torch.tensor([0.1, 0.5, 0.9], device=device), dim=1)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        if j == 0 or ((j // batch + 1) % 100 == 0):
            print(tag, j + len(ix), round(perf_counter() - now, 1), flush=True)
    p = np.mean(samples[:, :, 0] > GATE, axis=1)
    up = np.mean(samples[:, :, 1] > 1.0e-5, axis=1)
    miss = (p - (y[:, 0] > GATE)) ** 2
    direction = (up - (y[:, 1] > 1.0e-5)) ** 2
    print(
        "score",
        tag,
        "Brier",
        round(miss.mean(), 6),
        "prob",
        round(p.mean(), 4),
        "obs",
        round((y[:, 0] > GATE).mean(), 4),
        "up",
        round(direction.mean(), 6),
        round(perf_counter() - now, 1),
        flush=True,
    )
    save(dump, samples=samples, y=y, t=t, sym=np.array(sym), step_q=step_q, word_prob=word_prob)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("arms", nargs="+")
    args.add_argument("--seeds", nargs="+", type=int, default=[47])
    args.add_argument("--draws", type=int, default=128)
    args.add_argument("--period", type=int, default=3600)
    args.add_argument("--batch", type=int, default=24)
    args.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args.add_argument("--season", default="nov")
    args.add_argument("--aux", type=float, default=1.0)
    a = args.parse_args()
    torch.set_num_threads(2)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    for seed in a.seeds:
        for arm in a.arms:
            experiment(arm, seed, a.season, a.device, a.period, a.draws, a.batch, a.aux)
