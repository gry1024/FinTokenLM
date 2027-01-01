"""Train a student that knows only I,P,D to mimic the original W predictor.
The residual is quantized once, before any sequence training or target-market read.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None

from engine.market import BASE, CACHE, save
from engine.codec import assign
from language.lexicon import network, standard, project, centroids
from language.tape import prepare
from meaning.revision.learn import ORIGIN, source, old_prob, new_prob, design, load_fit, leaves, FACTOR
from meaning.revision.obtain import months
from cohort import panel
from context.levels import infer

ARMS = ("T0", "W", "S", "C", "D", "R", "V", "E", "X", "XW", "XE")
DIR = CACHE / "alphabet"
GROUPS = tuple(ORIGIN)


def fold(g, m):
    return panel.home(ORIGIN[g]) / "walk" / m / "sequence"


def student_input(ids, lex, j):
    i, p, d = ids.T[:3]
    body = lex.d["body"].mean(1)[d]
    ii = j[:, None] + np.arange(-11, 1)
    rv = lex.amp[i][ii]
    pace = lex.rate[p][ii]
    unit = body[ii]
    peak = d[ii] >= 7
    features = [
        np.stack([np.log(0.06 + rv), np.log(0.1 + pace), unit, peak], axis=2).reshape(len(j), 48)
    ]
    for k in (1, 3, 6, 12):
        r = rv[:, -k:]
        magnitude = np.linalg.norm(r, axis=1)
        features.append(
            np.column_stack(
                [
                    np.log(0.06 + magnitude / np.sqrt(k)),
                    np.log(0.1 + pace[:, -k:].mean(1)),
                    np.arcsinh((unit[:, -k:] * r).sum(1) / (0.1 + magnitude)),
                    peak[:, -k:].mean(1),
                ]
            )
        )
    return np.column_stack(features).astype("f")


def read_student(m):
    with np.load(DIR / m / "student.npz") as f:
        return dict(f)


def fit_student(g, m, lex):
    dest = DIR / m / "student.npz"
    if dest.exists():
        return
    data = []
    for sym in BASE:
        b, t, u = source(g, m, sym)
        j = np.flatnonzero((t >= panel.date(m, -3)) & (t + 3900 <= panel.date(m, -2)))
        x, _, _, ids = prepare(b, t, u)
        _, p = old_prob(x[j], lex)
        data.append((student_input(ids, lex, j), p))
    obs, prob = map(np.concatenate, zip(*data))
    del data
    mu, sd = standard(obs)
    obs = ((obs - mu) / sd).clip(-5, 5)
    student = network(obs, prob, lex.d["multiplier"], seed=302, device="cpu")
    residual = (prob - project(obs, student)) * lex.d["factor"]
    centers = centroids(residual)
    ordering = np.argsort(centers[:, 48])
    counts = np.bincount(assign(residual, centers[ordering]), minlength=32)
    save(dest, **student, mean=mu, sd=sd, book=centers[ordering], counts=counts)


def make_codes(raw, j, lex, specs, models, student):
    b, t, u = raw
    x, c = design(b, t, u, j)
    _, _, _, ids = prepare(b, t, u)
    _, w = old_prob(x, lex)
    residual = (w - new_prob(student_input(ids, lex, j), student)) * lex.d["factor"]
    v = new_prob(x, models["V"])
    result = dict(
        R=infer(specs["ratio"], x[:, :64])[0],
        D=leaves(x, models["D"]),
        C=c[:, 0],
        V=assign(v * FACTOR, models["V"]["book"]),
        E=assign(residual, student["book"]),
    )
    return {k: a.astype("u1") for k, a in result.items()}


def train_data(g, m):
    out = DIR / m / "extra.npz"
    if out.exists():
        return
    tic = time.monotonic()
    lex = panel.lexicon(ORIGIN[g], m)
    fit_student(g, m, lex)
    student = read_student(m)
    models = load_fit(m)
    specs = panel.specs(ORIGIN[g], m)
    source_path = fold(g, m) / "inputs"
    assert (source_path / "ready").read_text() == " ".join(BASE)
    times = np.load(source_path / "time.npy")
    records = []
    for a, tt in zip(BASE, times):
        b, t, u = source(g, m, a)
        j = np.searchsorted(t, tt)
        assert np.array_equal(t[j], tt) and j.min() >= 11
        records.append(make_codes((b, t, u), j, lex, specs, models, student))
    data = {k: np.concatenate([d[k] for d in records]) for k in records[0]}
    save(out, **data)
    print("prepared", m, len(data["V"]), round(time.monotonic() - tic, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    p.add_argument("--months", nargs="+")
    args = p.parse_args()
    import torch

    torch.set_num_threads(2)
    with threadpool_limits(2):
        for g in args.groups:
            for m in months(g)[4:]:
                if not args.months or m in args.months:
                    train_data(g, m)
