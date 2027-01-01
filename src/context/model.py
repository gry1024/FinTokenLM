"""A pair of small word tables. Public inference, NumPy and SciPy only.

The reader receives two integer identifiers for each requested task.
During inspection we also return the counterfactual rows and codebook support.
"""

from pathlib import Path
import numpy as np
from engine.market import ROOT, GATE, blocks
from language.tape import prepare, rolling
from language.lexicon import Lexicon
from context.levels import infer

HOME = ROOT / "src/context" / "weights"
KINDS = ("risk", "ratio", "vol", "count", "past")
PAIR = ("risk", "speed")


def archive(path):
    with np.load(path) as f:
        return dict(f)


class Reader:
    def __init__(self, base=HOME, lex=None):
        self.lexicon = lex if lex is not None else Lexicon()
        self.base = Path(base)
        self.spec = {k: archive(self.base / f"{k}.npz") for k in KINDS}
        self.cuts = archive(self.base / "cuts.npz")
        self.tables = {k: archive(self.base / (k + "-law.npz")) for k in PAIR}

    def code(self, b, t, u, length=1):
        x, k, a, c = prepare(b, t, u)
        ids = {name: infer(spec, x[-length:])[0] for name, spec in self.spec.items()}
        lex = self.lexicon
        _, _, _, w, shape = lex.encode(x[-length:], k[-length:])
        v, m, _, n = a[:, :4].astype("d").T

        def rv(q, z):
            return np.log(0.06 + np.sqrt((rolling(q * q, z) / z).clip(0)))

        def pace(z):
            return np.log(0.1 + rolling(n, z) / z)

        hist = dict(
            n=pace(12),
            long=rv(v, 72),
            n6=pace(72),
            minute=rv(m, 12),
            short=rv(v, 1),
            nshort=pace(1),
            acceleration=rv(v, 12) - rv(v, 72),
            rush=pace(12) - pace(72),
        )
        for key, var in hist.items():
            ids[key] = np.searchsorted(self.cuts[key], var[-length:], side="left").astype("u1")
        ids.update(
            word=w.astype("u1"),
            shape=shape.astype("u1"),
            time=((t[-length:] % 86400) // 3600).astype("u1"),
        )
        return ids

    def read(self, ids, subset=None):
        out = {}
        for task, tables in self.tables.items():
            for name, tab in tables.items():
                if subset is not None and name not in subset:
                    continue
                loc = tuple(ids[k] for k in name.split("+"))
                out[task + "__" + name] = tab[loc][..., 2].astype("f")
        return out

    def forecast(self, tapes, units):
        assets = sorted(tapes)
        code = []
        past = []
        ticks = []
        for name in assets:
            b, t = blocks(tapes[name])
            unit = units[name]
            code.append(self.code(b, t, unit))
            ticks.append(t[-1])
            past.append(
                [
                    float(np.linalg.norm(b[-12:, 11]) / (GATE * unit[0])),
                    b[-12:, 4].mean() / unit[2],
                    unit[2],
                ]
            )
        ids = {k: np.array([s[k][0] for s in code], dtype="u1") for k in code[0]}
        if len(set(ticks)) != 1:
            raise ValueError("inconsistent snapshots")
        return dict(
            assets=np.array(assets), origin=ticks[0], previous=np.asarray(past), **ids, **self.read(ids)
        )
