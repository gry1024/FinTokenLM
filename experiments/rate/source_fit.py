"""Learn all quantizers and calibration maps using the original issuer groups."""

from __future__ import annotations

import resource
import sys
from pathlib import Path
from time import process_time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from threadpoolctl import threadpool_limits

from rate.channels import fit
from rate.data import load, paths, periods, save


def prepare(group, m):
    folder, _ = paths(group, m)
    path = folder / "quantizers.npz"
    if not path.exists():
        t = process_time()
        spec = fit(load(folder / "vocab.npz"), load(folder / "cal.npz"))
        save(path, **spec)
        print(
            "fit",
            group,
            m,
            round(process_time() - t, 2),
            resource.getrusage(0).ru_maxrss,
            flush=True,
        )
    return path


if __name__ == "__main__":
    with threadpool_limits(1):
        group = sys.argv[1]
        for m in sys.argv[2:] or periods(group):
            prepare(group, m)
