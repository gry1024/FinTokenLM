"""Cache the same chronological stream for every vocabulary ablation."""

from __future__ import annotations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from language.tape import prepare, PATH
from engine.market import SOURCE, NEW, save
from engine.fields import series


def create(key="dev"):
    dest = PATH / key
    dest.mkdir(exist_ok=True, parents=True)
    if key == "dev":
        assets = SOURCE
        stream = lambda s: series(s)
    elif key == "blind":
        assets = NEW
        stream = lambda s: series(s, "blind")
    else:
        raise ValueError(key)
    for idx, name in enumerate(assets):
        path = dest / f"{name}.npz"
        if path.exists():
            continue
        b, t, u = stream(name)
        x, k, a, c = prepare(b, t, u)
        save(path, t=t, u=u, x=x, k=k, a=a, c=c)
        if idx % 8 == 0:
            print(name, len(t), flush=True)


def one(key, s):
    with np.load(PATH / key / f"{s}.npz") as f:
        return {k: f[k] for k in f.files}


if __name__ == "__main__":
    create(sys.argv[1] if len(sys.argv) > 1 else "dev")
