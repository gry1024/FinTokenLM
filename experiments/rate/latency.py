"""Descriptive, in-process CPU timing for one UTC panel. Excludes features, network and disk."""

import sys
from pathlib import Path
from time import process_time_ns

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from rate.channels import protocol
from rate.data import ROOT, load, paths, periods
from rate.decision import GROUPS
from rate.evaluate import decode, pack, send, unpack, write

MODELS = {
    "C": (32, 32, 64),
    "H": (16, 16, 32),
    "S22": (2, 2, 4),
    "P4": (3, 2, 4),
    "P5": (3, 3, 5),
    "F44": (4, 4, 8),
    "S33": (3, 3, 6),
}


def measure(folder, src):
    d = load(folder / "evaluation.npz")
    q = load(src / "quantizers.npz")
    sizes = d["valid"].sum(1)
    starts = np.r_[0, sizes.cumsum()]
    # 24 evenly spaced clocks from each month. Median of five hot invocations.
    for name, (r, c, bits) in MODELS.items():
        encoder, readers, _ = protocol(q, name)
        for clock in np.linspace(0, len(sizes) - 1, 24, dtype=int):
            subset = slice(starts[clock], starts[clock + 1])
            v = {k: d[k][subset] for k in ("side", "p")}
            count = sizes[clock : clock + 1]
            times = np.zeros((6, 2))
            for i in range(6):
                t = process_time_ns()
                block = pack(send(v, name, r, c, encoder), bits, count)
                t2 = process_time_ns()
                decode(v["side"], name, r, c, unpack(block, bits, count), readers)
                end = process_time_ns()
                times[i] = [t2 - t, end - t2]
            yield name, int(count[0]), len(block), *np.median(times[1:] / 1000.0, axis=0)


def panel(g):
    measured = {k: [] for k in MODELS}
    for m in periods(g):
        src, path = paths(g, m)
        for key, *item in measure(path, src):
            measured[key].append(item)
    for key, data in measured.items():
        x = np.asarray(data)
        yield {
            "group": g,
            "name": key,
            "frames": len(x),
            "active_avg": x[:, 0].mean(),
            "bytes_avg": x[:, 1].mean(),
            "send_p50_us": np.median(x[:, 2]),
            "read_p50_us": np.median(x[:, 3]),
            "send_p95_us": np.quantile(x[:, 2], 0.95),
            "read_p95_us": np.quantile(x[:, 3], 0.95),
        }


if __name__ == "__main__":
    with threadpool_limits(1):
        write(ROOT / "latency.csv", [row for g in GROUPS for row in panel(g)])
