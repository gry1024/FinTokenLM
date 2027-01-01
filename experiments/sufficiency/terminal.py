"""Branch exactly once at the final input of the frozen V1 word reader."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
FIELD = next(
    p for d in ROOT.parents for p in (d, d / "field") if (p / "src/engine/market.py").is_file()
)
sys.path.insert(0, str(FIELD))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(FIELD) / _sub)) if (Path(FIELD) / _sub).is_dir() else None
from cohort.panel import home, lexicon
from engine.law import survival
from engine.market import GATE
from language.model import Model, mix
from language.stream import LENGTH
from language.tape import clock, anchor

SEEDS = (47, 131, 509)


def load(group, m, seed):
    net = Model(lexicon(group, m), "word")
    file = home(group) / "walk" / m / "sequence" / f"word-{seed}.pt"
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True)["params"])
    return net.eval()


def rope(x, sine, cosine):
    a, b = x.chunk(2, -1)
    return torch.cat((a * cosine - b * sine, b * cosine + a * sine), dim=-1)


def split(block, x):
    batch, n, width = x.shape
    z = block.qkv(block.a(x))
    return z.view(batch, n, 3, block.heads, width // block.heads).permute(2, 0, 3, 1, 4).unbind(0)


def complete(block, h, attention):
    h = h + block.proj(attention.transpose(1, 2).reshape(h.shape))
    return h + block.ff(block.b(h))


def embed(net, values, times):
    x = torch.cat(
        [times.new_zeros(times.shape[:-1] + (64,)), net.book[values[..., 3]], times], -1
    )
    h = net.inputs(x)
    for j, embedder in enumerate(net.prefix):
        h = h + 0.33 * embedder(values[..., j])
    return net.in_layer(h)


def branch(net, past, variants, mask):
    """Common causal prefix. All final candidates have the same position,
    and attention masks prevent one hypothetical value from seeing any other.
    Skip past query evaluation in the last layer.
    """
    angles = (net.sine[: LENGTH - 1], net.cosine[: LENGTH - 1])
    last = (net.sine[LENGTH - 1], net.cosine[LENGTH - 1])
    for j, block in enumerate(net.blocks):
        if j < len(net.blocks) - 1:
            past, (key, val) = block(past, angles)
        else:
            _, key, val = split(block, past)
            key = rope(key, *angles)
        query, kk, vv = split(block, variants)
        key = torch.cat([key, rope(kk, *last)], dim=-2)
        val = torch.cat([val, vv], dim=-2)
        h = F.scaled_dot_product_attention(rope(query, *last), key, val, attn_mask=mask)
        variants = complete(block, variants, h)
    return net.out(variants)


@torch.inference_mode()
def forward(net, ids, t, scale, ix, batch=48):
    token = torch.as_tensor(ids, dtype=torch.long)
    t = torch.as_tensor(clock(t))
    built = embed(net, token, t)
    ix = torch.as_tensor(ix, dtype=torch.long)
    scale = torch.as_tensor(scale, dtype=torch.float32)
    lag = torch.arange(1 - LENGTH, 0)
    words = torch.arange(32)
    mask = torch.cat(
        [torch.ones(32, LENGTH - 1, dtype=torch.bool), torch.eye(32, dtype=torch.bool)], 1
    )
    probs = []
    for target in ix.split(batch):
        history = built[target[:, None] + lag]
        values = token[target][:, None].expand(-1, 32, -1).clone()
        values[..., 3] = words
        variants = embed(net, values, t[target][:, None].expand(-1, 32, -1))
        h = branch(net, history, variants, mask)
        theta = mix(net.hour(h), scale[target, None], True)
        probs.append(survival(theta.numpy(), np.log(GATE)))
    return np.vstack(probs)


@torch.inference_mode()
def exact(net, ids, t, scale, ix):
    gather = ix[:, None] + np.arange(1 - LENGTH, 1)
    data = dict(
        ids=torch.as_tensor(ids[gather], dtype=torch.long), cal=torch.as_tensor(clock(t)[gather])
    )
    h, _ = net.encoder(data)
    theta = mix(net.hour(h[:, -1]), torch.as_tensor(scale[ix]), True)
    return survival(theta.numpy(), np.log(GATE))


def compute(g, m, batch):
    from market import history, symbols, data, issued, job

    file = job(g, m, "teacher")
    if file.exists():
        return
    file.parent.mkdir(exist_ok=True)
    lex = lexicon(g, m)
    clock, actual, y = issued(g, m)
    inputs = []
    models = [load(g, m, seed) for seed in SEEDS]
    for j, s in enumerate(symbols(g)):
        source = data(g, s, m)
        if source is None:
            continue
        raw, ix = source
        _, _, codes, w = history(raw, ix, lex)
        ids = np.column_stack([codes, w])
        t = raw[1]
        lookup = np.searchsorted(clock, t[ix])
        scale = anchor(lex.amp[ids[:, 0]])
        prob = np.zeros((len(ix), 32), "f")
        for net in models:
            prob += forward(net, ids, t, scale, ix, batch) / len(SEEDS)
        pred = prob[np.arange(len(ix)), w[ix]]
        expected = actual[lookup, j]
        if not np.allclose(pred, expected, atol=3e-6, rtol=1.0e-6):
            raise ValueError(
                (
                    g,
                    m,
                    s,
                    "unaltered reader deviates from original",
                    np.max(np.abs(pred - expected)),
                )
            )
        inputs.append(
            dict(
                t=t[ix],
                asset=np.full(len(ix), j, "i2"),
                w=w[ix],
                p=prob,
                y=y[lookup, j],
                issued=expected,
            )
        )
    arr = {key: np.concatenate([a[key] for a in inputs]) for key in inputs[0]}
    if len(arr["w"]) != np.isfinite(actual).sum():
        raise ValueError("different panel")
    np.savez(file, **arr)


if __name__ == "__main__":
    import argparse, time, resource
    from cohort.panel import periods

    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+", choices=["client", "cohort", "early"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    for g in args.groups:
        for m in periods(g):
            compute(g, m, args.batch)
            print(
                "read",
                g,
                m,
                "rss",
                resource.getrusage(0).ru_maxrss // 1024,
                "elapsed",
                round(time.monotonic() - start, 2),
                flush=True,
            )
