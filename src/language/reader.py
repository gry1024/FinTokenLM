"""Forecast from a 25-hour live tape. The first hour is feature warm-up only."""

from __future__ import annotations
import numpy as np
import torch
from engine.market import GATE, blocks
from engine.codec import predicted_cdf
from language.tape import clock, prepare
from language.stream import features, LENGTH
from language.lexicon import Lexicon
from language.fit import ckpt, read, SEEDS
from language.generate import Generator, aggregate, STEPS

ARMS = ("word", "base", "raw", "candle", "raw_word", "soft", "shape")
DRAWS = 128
N_VIEW = 8
QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


def history(tape, units, lex):
    names = sorted(tape)
    frames = []
    for sym in names:
        g = tape[sym]
        b, t = blocks(g)
        if len(b) < LENGTH + 12:
            raise ValueError("need 25 hours of completed observations")
        x, k, a, c = prepare(b, t, np.array(units[sym]))
        f = features(dict(x=x, k=k, a=a, c=c, t=t), lex)
        f["state"] = a
        f["close"] = g[19::20, 4]
        frames.append(f)
    d = {k: np.stack([a[k][-LENGTH:] for a in frames], axis=0) for k in frames[0]}
    return d, names


def summarize(ids, v, values, word, levels):
    # Shapes [assets, draws, steps, ...]. Display paths are the first draws in each seed.
    net = v[:, :, 1:, 1].cumsum(2)
    vv = torch.sqrt(v[:, :, 1:, 0].square().cumsum(2))
    q = lambda z: torch.quantile(z, levels, dim=1).permute(1, 2, 0)
    p = (values[..., 0] > GATE).float().mean(1)
    up = (values[..., 1] > 1.0e-5).float().mean(1)
    report = dict(prob=p, up=up, vol_q=q(vv), price_q=q(net), totals=q(values))
    if word:
        prob = torch.nn.functional.one_hot(ids[..., 3], 32).float().mean(1)
        report["words"] = prob
    return report


class Reader:
    def __init__(self, units, train="fit", arms=ARMS, seeds=SEEDS, device="cpu"):
        self.units = units
        self.lex = Lexicon()
        self.device = device
        self.seeds = seeds
        self.run = {a: [read(ckpt(a, train, s), device) for s in seeds] for a in arms}
        self.q = torch.tensor(QUANTILES, device=device)

    @torch.inference_mode()
    def forecast(self, tape, draws=DRAWS):
        d, assets = history(tape, self.units, self.lex)
        origin = int(d["time"][0, -1])
        if not (d["time"][:, -1] == origin).all():
            raise ValueError("mixed timestamps")
        units = np.array([self.units[k] for k in assets])
        pack = dict(
            assets=np.array(assets),
            origin=origin,
            units=units[:, 0],
            scales=units,
            context=d["ids"][:, :, :4],
            state=d["state"][:, :, [0, 2, 3]],
            last=d["close"][:, -1],
            price=d["close"],
            draws=draws * len(self.seeds),
            levels=np.asarray(QUANTILES),
        )
        data = {
            k: torch.tensor(d[k], device=self.device, dtype=torch.long if k == "ids" else None)
            for k in ("x", "k", "z", "ids", "ac", "cal")
        }
        when = clock(np.full((len(assets), 1), origin) + np.arange(1, STEPS + 1) * 300)
        when = torch.as_tensor(when, device=self.device)
        for a, nets in self.run.items():
            params = []
            iv = []
            ids = []
            v = []
            for seed, m in zip(self.seeds, nets):
                h, _ = m.encoder(data)
                scale = data["ac"][:, -1, m.scale]
                from language.model import mix

                params.append(mix(m.hour(h[:, -1]), scale, True).cpu().numpy())
                iv.append(m.amplitude(h[:, -1], scale).cpu().numpy())
                if a in ("word", "base"):
                    gen = Generator(m, self.lex, seed + origin)
                    i, z = gen.sample({k: data[k] for k in ("ids", "cal")}, when, draws)
                    ids.append(i)
                    v.append(z)
            pack[a] = predicted_cdf(np.stack(params))
            pack[a + "_next_i"] = np.mean(iv, axis=0)
            if v:
                all_ids = torch.cat(ids, 1)
                blocks_ = torch.cat(v, 1)
                sampled = aggregate(blocks_)
                stats = summarize(all_ids, blocks_, sampled, a == "word", self.q)
                for name, z in stats.items():
                    pack[a + "_ar_" + name] = z.cpu().numpy()
                pack[a + "_ar_samples"] = sampled.cpu().numpy()
                if a == "word":
                    pack["branches"] = (
                        torch.cat([w[:, :N_VIEW] for w in ids], dim=1).to(torch.uint8).cpu().numpy()
                    )
                    pack["values"] = torch.cat([z[:, :N_VIEW] for z in v], dim=1).cpu().numpy()
        return pack
