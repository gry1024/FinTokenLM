"""Replay historical 16-market batches. No feed access, orders, training or ledgers."""
from __future__ import annotations

import csv
import os
from pathlib import Path
import json
import platform
import sys
import time
import resource

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
import numpy as np
from engine.market import CACHE, NEW
from language.lexicon import Lexicon
from meaning.wire import send
from meaning.cost import fast

UNITS = np.array([send.UNIT[s] for s in NEW])
TABLE = np.fromfile(HERE.parent / "W.u16", "<u2").reshape(32, 66)
SAMPLE = np.array([0, 100, 200, 300, 400, 500, 600, 693])
REPEAT = {
    "wire_four": 1, "cells_X": 3, "cells_W": 3, "cells_C": 10, "cells_S": 3, "cells_teacher": 3,
    "X_W": 12, "X_C_tape": 12, "X_S": 12, "X_teacher": 12,
    "recv_W22": 50, "recv_W66": 50, "recv_file22": 1, "recv_prob22": 50, "empty": 50,
}


def expected():
    with np.load(HERE.parent / "data/december.npz") as f:
        t = f["t"].reshape(-1, 16).astype("i8")
        assert np.all(t == t[:, :1])
        assert np.all(f["asset"].reshape(-1, 16) == np.arange(16))
        w, s = f["codes"][:, 3:5].T
    with np.load(HERE.parent / "challenge/december.npz") as f:
        labels = np.column_stack([w, s, f["C"], f["H"]]).reshape(-1, 16, 4)
    return t[:, 0], labels


def archives(t):
    frames = np.empty((len(t), 16, 260, 8), "d")
    for j, asset in enumerate(NEW):
        values = []
        for day in range(1, 31):
            path = CACHE / "market" / f"{asset}-2026-12-{day:02d}-cells.npz"
            with np.load(path) as f:
                values.append(f["g"])
        g = np.vstack(values)
        idx = np.searchsorted(g[:, 0] * 15, t)
        frames[:, j] = g[idx[:, None] + np.arange(-260, 0)]
    assert np.all(frames[..., 0] * 15 == t[:, None, None] + np.arange(-3900, 0, 15))
    return frames


def full_product(g, lex):
    codes = send.encode(g, lex)
    return {k: send.pack(ids) for k, ids in codes.items()}


def paths(g, lex):
    d = lex.d
    x = fast.x_from_cells(g, UNITS)
    payload = fast.word(x, d)
    p = fast.teacher(x, d)
    return dict(
        wire_four=lambda: full_product(g, lex),
        cells_X=lambda: fast.x_from_cells(g, UNITS),
        cells_W=lambda: fast.word(fast.x_from_cells(g, UNITS), d),
        cells_C=lambda: fast.from_cells(g, UNITS),
        cells_S=lambda: fast.shape(fast.x_from_cells(g, UNITS), d),
        cells_teacher=lambda: fast.teacher(fast.x_from_cells(g, UNITS), d),
        X_W=lambda: fast.word(x, d),
        X_C_tape=lambda: fast.from_x(x, UNITS, g),
        X_S=lambda: fast.shape(x, d),
        X_teacher=lambda: fast.teacher(x, d),
        recv_W22=lambda: fast.decode(payload, TABLE),
        recv_W66=lambda: TABLE[send.unpack(payload)],
        recv_file22=lambda: send.readout("W", send.unpack(payload)),
        recv_prob22=lambda: fast.read_probability(p),
        empty=lambda: None,
    )


def check(output, labels):
    """Check the current batch against both the real delivery path and historical records."""
    packets = output["wire_four"]
    for j, key in enumerate(send.ARMS):
        assert len(packets[key]) == 10
        np.testing.assert_array_equal(send.unpack(packets[key]), labels[:, j])
        if key != "H":
            assert packets[key] == output["cells_"+key], key
            assert packets[key] == output["X_"+key+("_tape" if key == "C" else "")], key
    base = TABLE[labels[:, 0]]
    np.testing.assert_array_equal(output["recv_W22"], base[:, 44:])
    np.testing.assert_array_equal(output["recv_W66"], base)
    np.testing.assert_array_equal(output["recv_file22"], base[:, 44:])
    assert output["cells_teacher"] == output["X_teacher"]
    assert output["recv_prob22"].tobytes() == output["X_teacher"]
    x = output["cells_X"]
    guessed = send.unpack(fast.from_x(x, UNITS))
    return guessed != labels[:, 2]


def timed(fn, count):
    cpu = time.process_time_ns()
    wall = time.perf_counter_ns()
    for _ in range(count):
        answer = fn()
    elapsed = time.perf_counter_ns() - wall
    used = time.process_time_ns() - cpu
    return answer, used/count, elapsed/count


def environment():
    info = Path("/proc/cpuinfo").read_text().splitlines() if Path("/proc/cpuinfo").exists() else []
    cpu = next((k.split(":", 1)[1].strip() for k in info if k.startswith("model name")), "unknown")
    import scipy
    return dict(cpu=cpu, python=platform.python_version(), system=platform.system(),
                numpy=np.__version__, scipy=scipy.__version__, repetitions=REPEAT,
                assets=NEW, unit=[list(row) for row in UNITS], rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run(t, frames, labels, save=False):
    lex = Lexicon()
    methods = paths(frames[0], lex)
    assert tuple(methods) == tuple(REPEAT)
    for _ in range(5):
        for fn in methods.values():
            fn()
    measured, teacher, disagreements = [], [], []
    for i, (stamp, g, ref) in enumerate(zip(t, frames, labels)):
        methods = paths(g, lex)
        items = list(methods.items())
        shift = i % len(items)
        output = {}
        times = {}
        for name, fn in items[shift:] + items[:shift]:
            ans, cpu, wall = timed(fn, REPEAT[name])
            output[name] = ans
            times[name+"_cpu_ns"] = cpu
            times[name+"_wall_ns"] = wall
        missed = check(output, ref)
        disagreements.append(missed)
        teacher.append(output["recv_prob22"])
        measured.append(dict(t=int(stamp), X_C_only_disagreements=int(missed.sum()), **times))
        if (i + 1) % 100 == 0:
            print("batches", i+1, flush=True)
    print("batches", len(measured), "C with X only", np.sum(disagreements))
    for k in REPEAT:
        arr = np.array([r[k+"_cpu_ns"] for r in measured])/1000
        print(k, "CPU us", np.round(np.quantile(arr, [.5,.95]),2), flush=True)
    if save:
        with (HERE/"batches.csv").open("w", newline="") as out:
            w = csv.DictWriter(out, fieldnames=list(measured[0]))
            w.writeheader()
            w.writerows(measured)
        np.savez_compressed(HERE/"teacher.npz", t=t, assets=NEW,
                            probabilities=np.stack(teacher), X_C_only_disagreements=np.stack(disagreements))
        np.savez_compressed(HERE/"sample.npz", t=t[SAMPLE], assets=NEW, frames=frames[SAMPLE])
        (HERE/"machine.json").write_text(json.dumps(environment(), indent=1)+"\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="rebuild full measurements from December archives")
    args = parser.parse_args()
    t, observed = expected()
    if args.full:
        run(t, archives(t), observed, save=True)
    else:
        with np.load(HERE/"sample.npz") as d:
            ix = np.searchsorted(t, d["t"])
            assert NEW == d["assets"].tolist() and np.array_equal(t[ix], d["t"])
            run(t[ix], d["frames"], observed[ix])
