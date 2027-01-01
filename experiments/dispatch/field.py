"""The same message is sent to a volatility reader and an activity reader.

The receipt retains the 5-bit packet as bytes as well as uncompressed diagnostic
outputs. The source tape has closed before either reader can consume it.
"""

from __future__ import annotations
import sys, json, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from threadpoolctl import threadpool_limits
import numpy as np
from engine.streamed import Window, run
from engine.market import ROOT, utc, blocks
from language.lexicon import Lexicon
from dispatch.coding import WIDTH
from dispatch.run import forecast
from grammar import brief

CONFIG = ROOT / "src/models" / "dispatch.npz"
CONTROLS = ("past", "cuts", "vol", "risk", "count")
CTRL = ROOT / "src/context" / "weights"


def packet(z):
    """MSB first, concatenated in the asset order of the source manifest."""
    code = np.asarray(z, dtype="u1")
    return np.packbits(((code[:, None] >> np.arange(4, -1, -1)) & 1).reshape(-1))


def load(path):
    with np.load(path) as z:
        return dict(z)


class Readers:
    def __init__(self):
        self.units = json.loads((ROOT / "src/models" / "units.json").read_text())
        self.lex = Lexicon()
        self.ctrl = {k: load(CTRL / (k + ".npz")) for k in CONTROLS}
        self.message = load(CONFIG)
        self.grammar = load(brief.LIVE)

    def forecast(self, tape):
        names = sorted(tape)
        grouped, grammar = [], []
        for s in names:
            b, t = blocks(tape[s])
            u = np.asarray(self.units[s])
            group = forecast(
                (b, t, u), int(t[-1]), int(t[-1]) + 1, self.lex.d, self.ctrl, self.message, 300
            )
            grouped.append(group)
            grammar.append(brief.causal((b, t, u), self.lex, self.ctrl, self.grammar))
        join = lambda a: {k: np.concatenate([v[k] for v in a]) for k in a[0]}
        states, values = join(grammar), join(grouped)
        origin = int(values["t"][0])
        if not np.all(values.pop("t") == origin):
            raise ValueError("UTC mismatch")
        text = brief.read(states, self.grammar)
        buf = packet(values["code__project_parity"])
        return dict(
            origin=origin,
            assets=np.array(names),
            packet=buf,
            units=np.array([self.units[s][0] for s in names]),
            **values,
            **text,
            **{"sequence__" + k: v for k, v in states.items()},
        )


def materials():
    paths = [
        CONFIG,
        brief.LIVE,
        ROOT / "src/models" / "units.json",
        ROOT / "src/language" / "weights" / "lexicon.npz",
        ROOT / "docs" / "两位读者前瞻.md",
    ]
    for sub, files in (
        ("dispatch", "coding run field prepare"),
        ("grammar", "trajectory compact brief"),
        ("context", "levels"),
        ("engine", "streamed market codec"),
        ("language", "lexicon tape"),
    ):
        paths.extend(ROOT / sub / (name + ".py") for name in files.split())
    paths.extend(CTRL / (k + ".npz") for k in CONTROLS)
    return paths, dict(bits=WIDTH, encoding="project_parity", order="msb-first", tasks=["risk", "speed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True)
    args = p.parse_args()
    with threadpool_limits(1):
        reader = Readers()
        files, config = materials()
        trials = [
            Window(ROOT / name, "desk", utc(args.start), files, config) for name in ("live", "pair")
        ]
        run(trials, reader)
