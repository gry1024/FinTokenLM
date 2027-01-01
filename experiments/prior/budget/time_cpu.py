"""Optional single-CPU timing. Uses shipped December parameters, no annual model cache."""

import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import sys
from time import process_time_ns, perf_counter_ns

import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from prior.budget.read import Panel, ask, mix
from engine.codec import AT, assign, predicted_cdf
from engine.market import blocks
from language.fit import ckpt, SEEDS, read
from language.lexicon import Lexicon, project
from language.model import mix as hour_law
from language.tape import raw_features, elementary, anchor, clock
from study.record import Observation

STAMP = 1798720200   # 2026-12-31 12:30 UTC, the example ATOM forecast.
HEADER = ("feature", "X", "tokenize", "T")


def histories():
    rows = []
    for folder in ("live", "pair"):
        source = Observation(ROOT / folder)
        g = source.cells(STAMP - 90000, STAMP)
        rows.extend(zip(g, source.scales))
    return rows


def first(row, lex):
    g, u = row
    b, t = blocks(g)
    x = raw_features(b, u)[0][-288:]
    x = ((x - lex.d["xmean"]) / lex.d["xsd"]).clip(-5, 5)
    v = b[-288:, 11] / u[0]
    sc = anchor(v.astype("f").astype(float))[-1]
    return b[-288:], u, x, clock(t[-288:]), sc


def encode(item, lex):
    b, u, x, _, _ = item
    ipd = elementary(b[:, 11] / u[0], b[:, 0] / u[0], b[:, 4] / u[2], b[:, 12] / u[0])
    z = ((project(x, lex.d) - lex.d["center"]) * lex.d["factor"]).astype("f")
    w = assign(z, lex.d["book"])
    return np.column_stack((ipd, w)), anchor(lex.amp[ipd[:, 0]])[-1]


def reader(networks, cal, scale, raw=None, ids=None):
    data = dict(ids=ids, x=raw, cal=cal)
    theta = []
    for net in networks:
        h, _ = net.encoder(data)
        theta.append(hour_law(net.hour(h[:, -1]), scale, True).numpy())
    return predicted_cdf(np.stack(theta), grid=np.array([1.]))[:, 0]


def stamp():
    return np.array([process_time_ns(), perf_counter_ns()], dtype=float)


def step_x(rows, lex, networks):
    start = stamp()
    inputs = [first(row, lex) for row in rows]
    cal = torch.from_numpy(np.stack([a[3] for a in inputs]))
    raw = torch.from_numpy(np.stack([a[2] for a in inputs]).astype("f2"))
    scale = torch.tensor(np.array([a[4] for a in inputs]))
    prep = stamp()
    p = reader(networks, cal, scale, raw=raw)
    request = ask(p.astype(float))
    end = stamp()
    return np.stack((prep - start, end - prep)) / 1e6, inputs, p, request


def step_t(inputs, p, lex, networks):
    start = stamp()
    enc = [encode(a, lex) for a in inputs]
    ids = torch.from_numpy(np.stack([a[0] for a in enc]).astype("i8"))
    scale = torch.tensor(np.array([a[1] for a in enc]))
    cal = torch.from_numpy(np.stack([a[3] for a in inputs]))
    prep = stamp()
    q = reader(networks, cal, scale, ids=ids)
    _ = mix(p.astype(float), q.astype(float)) >= .2
    end = stamp()
    return np.stack((prep - start, end - prep)) / 1e6, q


def estimate(trace, panel, measured, role, repeats):
    # For each repeat use the measured duration of the corresponding batch.
    # Full and gated share X. A skipped second batch costs zero.
    x = np.zeros((repeats, len(panel.hours)))
    for batch in np.unique(panel.size):
        x[:, panel.size == batch] = measured["X", batch].sum(1)[:, role, None]
    t = {}
    output = {}
    for method in ("X", "word", "full"):
        t[method] = np.zeros_like(x)
        for k in np.unique(trace[method]):
            if k:
                t[method][:, trace[method] == k] = measured["T", k].sum(1)[:, role, None]
        total = x + t[method]
        output[method] = dict(
            seconds=np.quantile(total.sum(1)/1000, [.25, .5, .75]).tolist(),
            mean_ms=np.median(total.mean(1)),
            p95_ms=np.median(np.quantile(total, .95, axis=1)),
            second_seconds=np.median(t[method].sum(1)/1000),
        )
    for k, left, right in (
        ("second_saved_pct", t["word"], t["full"]),
        ("total_saved_pct", x+t["word"], x+t["full"]),
        ("extra_over_X_pct", x+t["word"], x),
    ):
        sign = -1 if k.startswith("extra") else 1
        gain = 100 * sign * (1 - left.sum(1) / right.sum(1))
        output[k] = np.quantile(gain, [.25, .5, .75]).tolist()
    return output


@torch.inference_mode()
def run(group, repeats):
    panel = Panel(group)
    trace = {m: panel.totals(panel.how[m]).astype(int) for m in ("X", "word", "full")}
    size = {"X": sorted(set(panel.size)),
            "T": sorted((set(trace["word"]) | set(trace["full"])) - {0})}
    networks = {k: [read(ckpt(k, "fit", s), "cpu") for s in SEEDS] for k in ("raw", "word")}
    rows, lex = histories(), Lexicon()
    _, inputs, p, request = step_x(rows, lex, networks["raw"])
    _, q = step_t(inputs, p, lex, networks["word"])
    with np.load(ROOT / f"data/live/language/pred/{STAMP}.npz") as original:
        err = max(float(np.max(abs(original[arm][:, AT] - v[:16])))
                  for arm, v in (("raw", p), ("word", q)))
    if err > 1.e-5:
        raise ValueError(f"example probabilities not aligned: {err}")
    data = {(key, b): [] for key in size for b in size[key]}
    rng = np.random.default_rng(748)
    # One warmup cycle, then interleave every observed size for every repetition.
    for step in range(-1, repeats):
        jobs = list(data)
        rng.shuffle(jobs)
        for key, b in jobs:
            start = int(rng.integers(0, len(rows) - b + 1))
            sl = slice(start, start + b)
            if key == "X":
                dt = step_x(rows[sl], lex, networks["raw"])[0]
            else:
                dt = step_t(inputs[sl], p[sl], lex, networks["word"])[0]
            if step >= 0:
                data[key,b].append(dt)
    measured = {k:np.stack(v) for k,v in data.items()}
    histogram = {k:{int(n):int(a) for n,a in sorted(Counter(v).items())} for k,v in trace.items()}
    model = ""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        model = next((r.split(":", 1)[1].strip() for r in cpuinfo.read_text().splitlines()
                      if r.startswith("model name")), "")
    out = dict(group=group, complete=panel.complete, repeats=repeats, threads=1, seconds_stamp=STAMP,
               machine=platform.machine(), model=model, torch=str(torch.__version__), numpy=np.__version__,
               max_abs_error=err, histogram=histogram, medians_ms={})
    for key, role in (("cpu", 0), ("wall", 1)):
        out[key] = estimate(trace, panel, measured, role, repeats)
        out["medians_ms"][key] = {k:{} for k in HEADER}
        for (arm, b), v in measured.items():
            for part, duration in zip(HEADER[:2] if arm == "X" else HEADER[2:], np.median(v[:,:,role], 0)):
                out["medians_ms"][key][part][int(b)] = float(duration)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=("transfer", "prior"))
    cli.add_argument("--json", type=Path)
    cli.add_argument("--repeats", default=9, type=int)
    args = cli.parse_args()
    result = run(args.group, args.repeats)
    print(result["model"], result["torch"], "max_abs_error", result["max_abs_error"])
    print(json.dumps({k:result[k] for k in ("cpu","wall")}, indent=1))
    if args.json:
        args.json.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf8")
