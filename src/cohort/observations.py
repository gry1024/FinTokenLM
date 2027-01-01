"""Gather only available origins. Unequal horizons are kept through all scores."""

from __future__ import annotations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import GATE, save, CACHE
from engine.relay import CLIENTS
from language.tape import prepare
from language.stream import prepare_market, LENGTH
from context.readout import issue, infer
from cohort.panel import test_names, arrays, calendar, retrieve, home, lexicon, specs, store
from context.levels import infer as scalar
from study.evidence import inputs


class Panel:
    def __init__(self, group, month, source=None):
        self.group = group
        self.month = month
        self.assets = list(CLIENTS) if group == "client" else test_names(group)
        self.t = calendar(group, month)
        self.observations = []
        symbols = []
        clocks = []
        self.home = home(group)
        self.lex = lexicon(group, month)
        self.specs = specs(group, month)
        for j, name in enumerate(self.assets):
            if source:
                obj = source(name)
            elif group == "client":
                info = inputs(month, group, name)
                idx = np.searchsorted(info[1], self.t)
                obj = info, idx, self.t
            else:
                obj = retrieve(group, name, month)
            if obj is None:
                continue
            raw, ix, t = obj
            if not np.array_equal(raw[1][ix + 13], t + 3900):
                raise ValueError("missing label")
            self.observations.append((name, raw, ix, t))
            clocks.append(np.searchsorted(self.t, t))
            symbols.append(np.full(len(t), j))
        self.r = np.concatenate(clocks)
        self.c = np.concatenate(symbols)
        self.n = len(self.c)
        self.pos = (self.r, self.c)
        self.dim = (len(self.t), len(self.assets))
        self.folder = store(group) / month

    def grid(self, data, dtype="f"):
        x = np.asarray(data)
        v = np.full(self.dim + x.shape[1:], np.nan, dtype=dtype)
        v[self.pos] = x
        return v

    def dump(self, tag, fields):
        save(
            self.folder / (tag + ".npz"),
            assets=np.asarray(self.assets),
            t=self.t,
            **{k: self.grid(v) for k, v in fields.items()},
        )

    def simple(self):
        trees = arrays(self.group, self.month)
        batch = {}
        for s, raw, ix, t in self.observations:
            b, stamps, u = raw
            rows = issue(raw, int(t[0]), int(t[-1]) + 3900, 3600, self.lex, self.specs)
            if not np.array_equal(rows.pop("t"), t):
                raise ValueError(s + " UTC mismatch")
            y = rows.pop("y")
            numer = np.linalg.norm(b[ix[:, None] + np.arange(-11, 1), 11], axis=1)
            phase = np.column_stack([t, t % 86400])
            d = dict(
                y=y[:, 0],
                speed=y[:, 1],
                previous=numer / (GATE * u[0]),
                n0=y[:, 3],
                n1=y[:, 2],
                gate=np.full(len(ix), u[0] * GATE),
                net=b[ix[:, None] + np.arange(2, 14), 0].sum(1),
            )
            for k in ("past", "word", "shape", "vol", "n", "time", "count", "risk", "ratio"):
                d["id__" + k] = rows[k]
            for task, table in trees.items():
                message = infer(rows, table)
                state = "past" if task == "risk" else "n"
                for k, p in message.items():
                    if k.startswith(state + "+") or k in ("word", state):
                        d[task + "__" + k] = p
            for k, v in d.items():
                batch.setdefault(k, []).append(v)
        self.dump("context", {k: np.concatenate(v) for k, v in batch.items()})

    def sequence(self, device, extra=None, light=False):
        """The lexicon, scalar bins and optional extensions are frozen upstream."""
        import torch

        parts = {}
        select = []
        offset = 0
        for s, raw, ix, t in self.observations:
            b, stamps, u = raw
            start = ix[0] - (LENGTH - 1)
            stop = ix[-1] + 2
            sub = slice(start - 72, stop + 12)
            x, k, a, c = prepare(b[sub], stamps[sub], u)
            item = prepare_market(dict(t=stamps[sub], x=x, k=k, a=a, c=c), self.lex)
            keep = ["ids", "ac", "cal", "y"] if light else ["ids", "ac", "cal", "y", "x", "k", "z"]
            sel = slice(72, 72 + stop - start)
            data = {key: item[key][sel] for key in keep}
            if extra:
                data.update(extra(self, s, raw, sub, x, k, a, c, sel))
            if len(data["ids"]) != stop - start:
                raise ValueError("context length")
            for key, value in data.items():
                parts.setdefault(key, []).append(value)
            select.append(ix - start + offset)
            offset += stop - start
        tensors = {}
        for k in list(parts):
            x = np.concatenate(parts.pop(k))
            dtype = torch.long if x.dtype.kind in ("u", "i") else None
            tensors[k] = torch.as_tensor(x, dtype=dtype, device=device)
        self.ix = torch.as_tensor(np.concatenate(select), device=device, dtype=torch.long)
        self.data = tensors
        self.when = self.t[self.r]
        self.truth = tensors["y"][self.ix].cpu().numpy()
        return self


def extra_scalars(panel, s, raw, sub, x, k, a, c, sel):
    return {key: scalar(panel.specs[key], x[sel])[0] for key in ("vol", "risk", "ratio")}
