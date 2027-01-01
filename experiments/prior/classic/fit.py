"""Train just the three existing linear readers. One read-only market archive per process."""

import argparse
import os
from pathlib import Path
import resource
import sys
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None

import numpy as np
from proof.read import load


def features(raw, ix, lex, specs):
    """Keep only the three trailing RVs and the current word from the original feature builder."""
    from classic.reader import market
    from context.levels import hourly_y

    row = market(raw, ix, lex, specs)
    b, _, u = raw
    target = hourly_y((b[:, 11] / u[0]).astype("f")[:, None], ix)
    return dict(t=row["t"], z=row["z"][:, :5].copy(), w=row["w"][row["at"][:, -1]], target=target)


def train(group, m, lex, specs):
    from classic.experiment import year
    from classic.reader import logistic, month_start, residual_model
    from engine.market import BASE

    start, split, end = [month_start(m, delta) for delta in (-2, -1, 0)]
    frames = []
    for asset in BASE:
        raw = year(group, m, asset, True)
        t = raw[1]
        ix = np.flatnonzero((t >= start) & (t + 3900 <= end))
        frames.append(features(raw, ix, lex, specs))
    d = {k: np.concatenate([f[k] for f in frames]) for k in frames[0]}
    y = d["target"] > 1
    x = d["z"][:, 2:5]
    return dict(har=residual_model(d, split), logit=logistic(x, y),
                last=logistic(x, y, d["w"])), len(y)


def infer(fitted, x, w):
    from classic.reader import logit
    from engine.market import GATE

    beta, residual = fitted["har"]
    gap = np.log(GATE + .1) - np.column_stack([np.ones(len(x)), x]) @ beta
    return dict(har=1 - np.searchsorted(residual, gap, side="right") / len(residual),
                logit=logit(fitted["logit"], x), last=logit(fitted["last"], x, w))


def month(group, m, meta, proof, start):
    from cohort import panel

    path = panel.store(group) / m
    with np.load(path / "v1.npz") as net, np.load(path / "context.npz") as ctx:
        stamps, names, y = net["t"], net["assets"].tolist(), net["y"]
        available = np.isfinite(y)
        r, a = np.nonzero(available)
        at = slice(start, start + len(a))
        assert names == ctx["assets"].tolist() == meta["assets"]
        assert np.array_equal(stamps, ctx["t"]) and np.array_equal(available, np.isfinite(ctx["y"]))
        assert np.array_equal(stamps[r], proof["t"][at]) and np.array_equal(a, proof["asset"][at])
        for col in ("p__word", "p__raw", "y"):
            assert np.array_equal(net[col][available], proof[col][at])
        for col in ("y", "previous"):
            assert np.array_equal(ctx[col][available], proof[col][at])

    lex, specs = panel.lexicon(group, m), panel.specs(group, m)
    fitted, n = train(group, m, lex, specs)
    rows = {key: np.empty_like(y, dtype="d") for key in fitted}
    max_error = 0.
    for i, symbol in enumerate(names):
        valid = available[:, i]
        if not valid.any():
            continue
        tape, ix, time = panel.retrieve(group, symbol, m)
        assert np.array_equal(time, stamps[valid])
        obs = features(tape, ix, lex, specs)
        assert np.array_equal(obs["t"], time)
        assert np.array_equal(obs["target"] > 1, y[valid, i] > 1)
        max_error = max(max_error, float(np.max(np.abs(obs["target"] - y[valid, i]))))
        p = infer(fitted, obs["z"][:, 2:5], obs["w"])
        for k in rows:
            rows[k][valid, i] = p[k]
    return {k: v[available] for k, v in rows.items()}, n, max_error


def legacy_check(data):
    """Independently recover the published daily scores from the full market-hours."""
    with np.load(HERE.parents[2] / "experiments/classic/transfer.npz") as old:
        dates, which = np.unique(data["t"] // 86400, return_inverse=True)
        assert np.array_equal(dates, old["day"]) and np.array_equal(old["train"], data["train"])
        for model, k in (("har", "har"), ("logit", "logit"), ("logit+w1", "last")):
            new = np.bincount(which, (data[k] - data["event"]) ** 2)
            ref = old["loss"][:, old["names"].tolist().index(model)]
            print("max daily loss mismatch", model, np.max(abs(ref - new)))
            np.testing.assert_allclose(ref, new, atol=1.e-7, rtol=1.e-8)


def run(group):
    if group == "prior":
        os.environ.setdefault("QL_DATA", str(Path.home() / ".cache/quantllm/field/prior/run"))
    meta, proof = load(group)
    chunks, counts, errors = [], [], []
    offset = 0
    for m in meta["months"]:
        start = time.monotonic()
        pred, n, err = month(group, m, meta, proof, offset)
        offset += len(pred["har"])
        chunks.append(pred)
        counts.append(n)
        errors.append(err)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print(group, m, n, "train", len(pred["har"]), "score", round(time.monotonic() - start, 1),
              "seconds", round(peak), "MiB", "max |dy|", f"{err:.2g}", flush=True)
    assert offset == meta["n"]
    data = {k: np.concatenate([v[k] for v in chunks]) for k in chunks[0]}
    data.update(t=proof["t"], asset=proof["asset"], assets=meta["assets"], event=proof["y"] > 1,
                months=meta["months"], train=counts, max_target_delta=errors)
    if group == "transfer":
        legacy_check(data)
    np.savez_compressed(HERE / (group + ".npz"), **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("transfer", "prior"))
    run(parser.parse_args().group)
