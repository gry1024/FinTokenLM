"""Factorized causal Transformer.

Each row predicts a joint distribution for the *next* (I, P, D, W).
A second readout, which never sees the next four labels, predicts the
buffered one-hour realized-volatility distribution directly.
"""

from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from language.tape import MAG, NS
from engine.market import GATE

# Input to each arm = continuous stream, extra descriptor, elementary symbols, scale source.
# The 'raw' and 'raw_word' arms share every first-column numeric feature AND the same anchor.
GAMES = {
    "candle": ("k", "", False, 2),
    "raw": ("x", "", False, 1),
    "base": ("", "", True, 0),
    "word": ("", "hard", True, 0),
    "shape": ("", "shape", True, 0),
    "soft": ("", "z", True, 0),
    "raw_word": ("x", "hard", False, 1),
    "raw_soft": ("x", "z", False, 1),
    "raw_shape": ("x", "shape", False, 1),
    "permute": ("", "permute", True, 0),
}


def mix(u, scale, hour):
    # Location parameters are absolute natural logs, including the observed causal scale.
    center = (0.30 if hour else 0.50) * u[..., 0] + torch.log(scale * (math.sqrt(12.0) if hour else 1.0))
    a = (0.035 if hour else 0.065) + (0.18 if hour else 0.325) * F.softplus(u[..., 1])
    shock = center + 0.06 + 0.55 * F.softplus(u[..., 2])
    b = (0.05 if hour else 0.1) + (0.32 if hour else 0.50) * F.softplus(u[..., 3])
    w = 0.025 + 0.65 * torch.sigmoid(u[..., 4] - 1.25)
    return torch.stack((center, a, shock, b, w), -1)


def eval_survival(params, logline):
    a, b, c, d, w = params.unsqueeze(-2).unbind(-1)
    return (1 - w) * torch.sigmoid((a - logline) / b) + w * torch.sigmoid((c - logline) / d)


def hour_loss(y, params, delta):
    a, b, c, d, w = params.unbind(-1)
    target = y.clamp_min(0.06).log()
    left = (a - target) / b
    right = (c - target) / d
    la = -F.softplus(left) - F.softplus(-left) - b.log() + torch.log1p(-w)
    lb = -F.softplus(right) - F.softplus(-right) - d.log() + w.log()
    ll = -torch.logaddexp(la, lb)
    pr = eval_survival(params, delta).clamp(0.000001, 0.999999)
    truth = (target.unsqueeze(-1) > delta).float()
    # Specify the logarithmic score directly to avoid unsafe autocast of probability-space BCE.
    bce = -(truth * pr.log() + (1 - truth) * torch.log1p(-pr))
    penalty = 2 * (pr[..., 2] - truth[..., 2]).square()
    return (ll + 1.5 * (bce.mean(-1) + 0.5 * bce[..., 2] + penalty)).mean()


class Block(nn.Module):
    def __init__(self, width, heads, drop):
        super().__init__()
        self.heads = heads
        self.a = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.drop = nn.Dropout(drop)
        self.b = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(2 * width, width),
            nn.Dropout(drop),
        )

    def forward(self, x, angle, stored=None):
        batch, n, d = x.shape
        q, k, v = (
            self.qkv(self.a(x))
            .view(batch, n, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        sine, cosine = angle

        def rotate(h):
            i, j = h.chunk(2, -1)
            return torch.cat((i * cosine - j * sine, j * cosine + i * sine), dim=-1)

        q, k = rotate(q), rotate(k)
        if stored is not None:
            k = torch.cat((stored[0], k), dim=-2)
            v = torch.cat((stored[1], v), dim=-2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=stored is None)
        x = x + self.drop(self.proj(out.transpose(1, 2).reshape(batch, n, d)))
        return x + self.ff(self.b(x)), (k, v)


class Model(nn.Module):
    def __init__(self, lex, arm="word", width=64, heads=4, depth=2, drop=0.1):
        super().__init__()
        self.arm = arm
        self.xkey, self.extra, self.ids, self.scale = GAMES[arm]
        self.width = width
        # Dictionaries are shared input representations, fixed before sequence training.
        self.register_buffer("book", torch.tensor(lex.d["book"], dtype=torch.float32))
        shape = F.pad(torch.tensor(lex.d["shape"], dtype=torch.float32), (0, 2))
        self.register_buffer("shapes", shape)
        self.register_buffer("amp", torch.tensor(lex.amp, dtype=torch.float32))
        self.register_buffer("lines", torch.tensor(np.log(MAG), dtype=torch.float32))
        self.register_buffer(
            "offsets", math.log(GATE) + torch.tensor([-0.55, -0.22, 0.0, 0.18, 0.45, 0.8, 1.2])
        )
        # A random bijection is an ID renaming, not a meaningful placebo. 'permute' uses
        # a time lag (one week) in input tests only. The vocabulary labels are unchanged.
        self.inputs = nn.Linear(64 + 66 + 8, width)
        self.prefix = nn.ModuleList([nn.Embedding(n, width) for n in NS[:3]])
        self.in_layer = nn.Sequential(nn.LayerNorm(width), nn.Dropout(0.5 * drop))
        self.blocks = nn.ModuleList([Block(width, heads, drop) for _ in range(depth)])
        angle = torch.arange(1024).float()[:, None] * torch.pow(
            10000.0, -torch.arange(0, width // heads, 2).float() * heads / width
        )
        self.register_buffer("sine", angle.sin())
        self.register_buffer("cosine", angle.cos())
        self.out = nn.LayerNorm(width)
        self.i = nn.Linear(width, 6)
        self.hour = nn.Sequential(
            nn.Linear(width, width // 2), nn.SiLU(), nn.Dropout(0.5 * drop), nn.Linear(width // 2, 5)
        )
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, n)
                )
                for n in NS[1:]
            ]
        )
        self.cond = nn.ModuleList([nn.Embedding(n, width) for n in NS[:3]])

    def encoder(self, data, cache=None):
        ids = data["ids"]
        tim = data["cal"].float()
        first = data[self.xkey].float() if self.xkey else tim.new_zeros((*tim.shape[:-1], 64))
        if self.extra == "z":
            extra = data["z"].float()
        elif self.extra == "hard":
            extra = self.book[ids[..., 3]]
        elif self.extra == "shape":
            extra = self.shapes[ids[..., 4]]
        elif self.extra == "permute":
            extra = self.book[data["stale"]]
        else:
            extra = tim.new_zeros((*tim.shape[:-1], 66))
        h = self.inputs(torch.cat((first, extra, tim), dim=-1))
        if self.ids:
            for axis, embed in enumerate(self.prefix):
                h = h + 0.33 * embed(ids[..., axis])
        h = self.in_layer(h)
        offset = 0 if cache is None else cache[0][0].shape[-2]
        q = slice(offset, offset + h.shape[1])
        angle = (self.sine[q].to(h.dtype), self.cosine[q].to(h.dtype))
        out = []
        for j, layer in enumerate(self.blocks):
            h, stored = layer(h, angle, None if cache is None else cache[j])
            out.append(stored)
        return self.out(h), out

    def amplitude(self, h, scale):
        theta = self.i(h).float()
        dry = torch.sigmoid(theta[..., 5:] - 3.0)
        r = eval_survival(mix(theta, scale, False), self.lines)
        prob = torch.cat((1 - r[..., :1], r[..., :-1] - r[..., 1:], r[..., -1:]), -1)
        p = torch.cat((dry, (1 - dry) * prob), -1).clamp_min(1.0e-9)
        return p / p.sum(-1, keepdim=True)

    def read(self, h, scale, labels):
        ip = self.amplitude(h, scale)
        future = mix(self.hour(h).float(), scale, True)
        state = h
        preds = [ip.log()]
        for j, (embed, head) in enumerate(zip(self.cond, self.heads)):
            state = state + 0.65 * embed(labels[..., j])
            preds.append(F.log_softmax(head(state).float(), dim=-1))
        return preds, future

    def objective(self, data, labels, first=0, weight=1.0):
        h, _ = self.encoder(data)
        logits, future = self.read(h[:, first:], data["ac"][:, first:, self.scale], labels[:, first:, :])
        costs = []
        for j, p in enumerate(logits):
            costs.append(F.nll_loss(p.flatten(0, -2), labels[:, first:, j].flatten()))
        aux = hour_loss(data["y"][:, first:, 0], future, self.offsets)
        value = costs[0] + costs[1] + costs[2] + 0.60 * costs[3] + weight * aux
        return value, torch.stack([*costs, aux]).detach()


def inputs(arm):
    x, extra, _, _ = GAMES[arm]
    return ["ids", "ac", "cal", "y"] + ([x] if x else []) + (["z"] if extra == "z" else [])
