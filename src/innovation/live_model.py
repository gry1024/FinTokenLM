"""Frozen outcome-only readers. Their next-word head never receives a target W."""

from __future__ import annotations
import numpy as np
import torch
from torch.nn.functional import pad
from engine.market import blocks
from engine.codec import predicted_cdf
from language.fit import SEEDS
from language.tape import prepare
from language.model import mix
from language.stream import features, LENGTH
from language.lexicon import Lexicon
from innovation.order import order
from innovation.teacher import physical, Innovation
from innovation.stream import NAMES
from innovation.fit import layout, read

ARMS = (
    "raw",
    "raw_word",
    "x+delta",
    "x+order",
    "x+order_soft",
    "x+U",
    "base",
    "word",
    "path",
    "shape",
    "candle",
    "raw_shape",
    "raw_soft",
)


class Reader:
    def __init__(self, units, arms=ARMS):
        self.units = units
        self.lex = Lexicon()
        self.codec = Innovation()
        self.models = {arm: [read(arm, seed, "cpu") for seed in SEEDS] for arm in arms}

    def prepare(self, tape):
        asset = sorted(tape)
        stamps = []
        rows = []
        ext = []
        for s in asset:
            g = tape[s]
            u = np.array(self.units[s])
            b, t = blocks(g)
            if len(b) < LENGTH + 12:
                raise ValueError("25 hours needed")
            x, k, a, c = prepare(b, t, u)
            f = features(dict(x=x, k=k, a=a, c=c, t=t), self.lex)
            rows.append({key: f[key][-LENGTH:] for key in ("ids", "x", "k", "cal", "ac", "z")})
            v = physical(c, self.lex)
            u2, _ = order(g, u)
            sx = ((x - self.lex.d["xmean"]) / self.lex.d["xsd"]).clip(-5, 5)
            ext.append(np.column_stack([v, sx, u2])[-LENGTH:].astype("f"))
            stamps.append(int(t[-1]))
        if len(set(stamps)) != 1:
            raise ValueError("unsynchronized")
        extra = self.codec.encode(np.concatenate(ext))
        d = {
            k: torch.tensor(np.stack([r[k] for r in rows]), dtype=torch.long if k == "ids" else None)
            for k in rows[0]
        }
        codes = {
            k: torch.tensor(
                v.reshape(len(asset), LENGTH, *v.shape[1:]),
                dtype=torch.long if k in NAMES else torch.float16,
            )
            for k, v in extra.items()
        }
        return (
            d,
            codes,
            dict(
                assets=np.array(asset),
                origin=stamps[0],
                units=np.asarray([self.units[s][0] for s in asset]),
            ),
        )

    @torch.inference_mode()
    def forecast(self, tape):
        d, codes, out = self.prepare(tape)
        for key in NAMES:
            out["code__" + key] = codes[key][:, -1].numpy().astype("u1")
        for arm, models in self.models.items():
            params = []
            _, key = layout(arm)
            data = d.copy()
            if key in NAMES:
                data["ids"] = d["ids"].clone()
                data["ids"][..., 3] = codes[key]
            elif key:
                data["z"] = codes[key] if key != "U" else pad(codes[key], (0, 2))
            for model in models:
                h, _ = model.encoder(data)
                a = data["ac"][:, -1, model.scale]
                params.append(mix(model.hour(h[:, -1]).float(), a, True).numpy())
            out[arm] = predicted_cdf(np.stack(params))
        return out
