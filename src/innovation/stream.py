"""Time-aligned transition codes for the second, physics-only prediction experiment."""

from __future__ import annotations
from pathlib import Path
import sys, hashlib

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import SOURCE, NEW
from language.stream import load, cache, mapping
from language.lexicon import Lexicon
from innovation.order import PATH
from innovation.teacher import DEST, Innovation, part

NAMES = ("delta", "path", "order", "rich")


def folder(family):
    version = hashlib.sha256((DEST / "innovation.npz").read_bytes()).hexdigest()[:12]
    return PATH / f"{family}-{version}"


def prepare(family):
    place = folder(family)
    if (place / "ready").exists():
        return
    if family != "dev":
        from innovation.order import build

        build(family)
    place.mkdir(parents=True, exist_ok=True)
    symbols = SOURCE if family == "dev" else NEW
    enc = Innovation()
    lex = Lexicon()
    arrays = {}
    for j, a in enumerate(symbols):
        d, x = part(family, a, lex)
        z = enc.encode(x)
        for k, v in list(z.items()) + [("t", d["t"])]:
            if k not in arrays:
                arrays[k] = np.lib.format.open_memmap(
                    place / f"{k}.npy",
                    mode="w+",
                    shape=(len(symbols), *v.shape),
                    dtype="f2" if v.dtype.kind == "f" else v.dtype,
                )
            arrays[k][j] = v
        if j % 8 == 0:
            print(a, len(x), flush=True)
    for item in arrays.values():
        item.flush()
    (place / "ready").write_text(" ".join(symbols))


def view(place, k):
    return np.load(place / f"{k}.npy", mmap_mode="r")


def frame(season, field):
    family, symbols, _, _ = mapping(season)
    prepare(family)
    place = folder(family)
    t = view(place, "t")
    raw = load(season, ["time"])[0]["time"]
    j = np.searchsorted(t[0], raw[0, 0])
    ix = slice(j, j + raw.shape[1])
    if not np.array_equal(t[:, ix], raw):
        raise ValueError("clocks differ")
    return view(place, field)[:, ix]


if __name__ == "__main__":
    prepare(sys.argv[1] if len(sys.argv) > 1 else "dev")
