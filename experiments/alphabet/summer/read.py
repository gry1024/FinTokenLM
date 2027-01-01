"""The same eleven tests on the separate four-month sample. NumPy only."""

from pathlib import Path
import argparse, sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from alphabet import read


def pack():
    from engine.market import CACHE, save
    from meaning.transfer import obtain
    from meaning.transfer.read import load

    base = load()
    bins = {}
    for m in obtain.MONTHS[4:]:
        with np.load(CACHE / "alphabet-keep" / (m + ".npz")) as f:
            for k, v in f.items():
                bins.setdefault(k, []).append(v)
    d = {k: np.concatenate(v) for k, v in bins.items()}
    for key in ("t", "asset"):
        assert np.array_equal(base[key], d[key])
    for key in ("C", "D", "V"):
        assert np.array_equal(base["codes"][:, base["arms"].tolist().index(key)], d[key])
    save(
        HERE / "summer.npz",
        assets=base["assets"],
        tags=np.asarray(read.TAGS),
        p=np.column_stack([d["p__" + key] for key in read.TAGS]),
        nll=np.column_stack([d["ipd__" + key] for key in read.TAGS]),
        **{k: d[k] for k in ("t", "asset", "truth", "previous", "E", "R")},
    )
    save(
        HERE / "summer-seeds.npz",
        order=np.asarray(read.ORDERS),
        seeds=np.stack([d["seeds__" + key] for key in read.ORDERS], axis=2),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pack", action="store_true")
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    if args.pack:
        pack()
    read.DEST = HERE
    read.GROUPS = ("summer",)
    results = read.run()
    if args.save:
        read.write(results)
