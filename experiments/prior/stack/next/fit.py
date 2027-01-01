"""The frozen classic readers with two more current-identifier controls, CPU only."""

import argparse
import os
from pathlib import Path
import resource
import sys
import time

for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None

import numpy as np
from classic.experiment import year
from classic.reader import market, month_start, logistic, logit, residual_model
from context import levels
from cohort import panel
from engine.market import BASE
from prior.classic.fit import infer
from proof.read import load


def features(tape, ix, lex, specs):
    b, t, u = tape
    target = levels.hourly_y((b[:, 11] / u[0]).astype("f")[:, None], ix)
    row = market(tape, ix, lex, specs)
    at = row["at"][:, -1]
    return dict(t=t[ix], z=row["z"][:, :5].copy(), target=target,
                w=row["w"][at], shape=row["shape"][at],
                ratio=levels.infer(specs["ratio"], row["x"][at])[0])


def training(group, m, lex, specs):
    begin, split, end = [month_start(m, j) for j in (-2, -1, 0)]
    rows = []
    for name in BASE:
        tape = year(group, m, name, True)
        t = tape[1]
        ix = np.flatnonzero((t >= begin) & (t + 3900 <= end))
        rows.append(features(tape, ix, lex, specs))
    d = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    x, y = d["z"][:, 2:5], d["target"] > 1
    fitted = dict(har=residual_model(d, split), logit=logistic(x, y),
                  last=logistic(x, y, d["w"]), shape=logistic(x, y, d["shape"]),
                  ratio=logistic(x, y, d["ratio"]))
    return fitted, len(y)


def month(group, m, meta, proof, offset):
    folder = panel.store(group) / m
    with np.load(folder / "context.npz") as context, np.load(folder / "v1.npz") as net:
        symbols, stamps, truth = net["assets"].tolist(), net["t"], net["y"]
        available = np.isfinite(truth)
        t, j = np.nonzero(available)
        sl = slice(offset, offset + len(t))
        assert meta["assets"] == symbols == context["assets"].tolist()
        assert np.array_equal(stamps, context["t"]) and np.array_equal(available, np.isfinite(context["y"]))
        assert np.array_equal(stamps[t], proof["t"][sl]) and np.array_equal(j, proof["asset"][sl])
        for k in ("y", "p__raw", "p__word", "p__base"):
            assert np.array_equal(net[k][available], proof[k][sl])
        old_codes = {k: context["id__" + k] for k in ("word", "shape", "ratio")}
        assert np.array_equal(context["y"][available], proof["y"][sl])

    lex = panel.lexicon(group, m)
    specs = panel.specs(group, m)
    trained, n = training(group, m, lex, specs)
    p = {k: np.full(truth.shape, np.nan) for k in trained}
    ids = dict.fromkeys(old_codes, 0)
    for j, name in enumerate(symbols):
        mask = available[:, j]
        if not mask.any():
            continue
        tape, ix, t = panel.retrieve(group, name, m)
        item = features(tape, ix, lex, specs)
        assert np.array_equal(stamps[mask], t) and np.array_equal(item["t"], t)
        assert np.array_equal(item["target"] > 1, truth[mask, j] > 1)
        x = item["z"][:, 2:5]
        result = infer(trained, x, item["w"])
        for key in ("shape", "ratio"):
            result[key] = logit(trained[key], x, item[key])
        for key, value in result.items():
            p[key][mask, j] = value
        for k, recorded in old_codes.items():
            ids[k] += int(np.sum(item["w" if k == "word" else k] != recorded[mask, j]))
    return {k:v[available] for k, v in p.items()}, n, ids


def original(group, data):
    with np.load(ROOT / "experiments/classic" / (group + ".npz")) as old:
        days, pos = np.unique(data["t"] // 86400, return_inverse=True)
        assert np.array_equal(days, old["day"]) and np.array_equal(data["train"], old["train"])
        for key, column in (("har", "har"), ("logit", "logit"), ("last", "logit+w1")):
            losses = np.bincount(pos, (data[key] - data["event"])**2)
            legacy = old["loss"][:, old["names"].tolist().index(column)]
            print(group, column, "max daily loss difference", abs(losses - legacy).max())
            np.testing.assert_allclose(losses, legacy, rtol=1e-8, atol=1e-7)


def run(group):
    meta, proof = load(group)
    parts, counts, failures = [], [], []
    n = 0
    for m in meta["months"]:
        start = time.monotonic()
        p, train, misses = month(group, m, meta, proof, n)
        n += len(p["har"])
        parts.append(p)
        counts.append(train)
        failures.append(list(misses.values()))
        print(group, m, len(p["har"]), "settled", round(time.monotonic() - start, 1),
              "s", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), "MiB",
              "code differences", misses, flush=True)
    assert n == meta["n"]
    data = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    data.update(t=proof["t"], asset=proof["asset"], assets=meta["assets"], months=meta["months"],
                event=proof["y"] > 1, train=counts, code_disagreements=failures)
    original(group, data)
    np.savez_compressed(HERE / (group + ".npz"), **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("cohort", "early"))
    run(parser.parse_args().group)
