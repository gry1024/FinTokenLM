"""Look up conditional event frequencies for two 5-bit symbols.

An independent readout, trained only after the dictionary has been fixed.
It has no access to a recipient's history while making the probability table.
"""

from __future__ import annotations
import sys, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import save, GATE
from exp.window import PERIODS
from study.evidence import definition, inputs
from language.tape import prepare, clock
from context.learn import (
    PATH,
    KINDS,
    MEASURE,
    load,
    vocab,
    producers,
    development,
    interval,
    levels,
    past,
    targets,
)

EXTRA = ("word", "shape", "time")
ALL = KINDS + MEASURE + EXTRA
PRIOR = 128
TASKS = {"risk": ("past", 0, 1.0), "speed": ("n", 1, 1.75)}


def time_mask(t, lo, hi, step=None):
    ok = (t >= lo) & (t + 3900 <= hi)
    if step:
        ok &= t % step == 0
    return np.flatnonzero(ok)


def issue(raw, lo, hi, step, lex, controls, extended=False):
    b, t, u = raw
    ix = time_mask(t, lo, hi, step)
    sl = slice(ix[0] - 72, ix[-1] + 14)
    x, k, a, c = prepare(b[sl], t[sl], u)
    when = t[ix]
    ix = ix - ix[0] + 72
    proj = x[ix]
    output = dict(t=when, y=targets(a, ix))
    # Only the historical tail is made visible to each feature function.
    for name, spec in controls.items():
        if name == "cuts":
            continue
        code, _ = levels.infer(spec, proj)
        output[name] = code
    for name, val in past(a).items():
        output[name] = np.searchsorted(controls["cuts"][name], val[ix], side="left").astype("u1")
    output["time"] = ((when % 86400) // 3600).astype("u1")
    x0, k0, z, w, h = lex.encode(proj, k[ix])
    output.update(word=w.astype("u1"), shape=h.astype("u1"))
    if extended:
        output.update(x=x0.astype("f"), k=k0.astype("f"), z=z.astype("f"), element=c[ix])
    from language.tape import rolling

    # The 24h features require longer warm-up than the 1h dictionary.
    if extended:
        loix = np.searchsorted(t, when[0]) - 1
        if loix < 287:
            raise ValueError("need one day")
        a2 = b[:, 11] / u[0]
        n2 = b[:, 4] / u[2]
        loc = np.searchsorted(t, when)
        output["anchors"] = np.column_stack(
            [np.log(0.06 + np.sqrt((rolling(a2 * a2, k)[loc] / k).clip(0))) for k in (1, 3, 12, 72, 288)]
            + [np.log(0.1 + rolling(n2, k)[loc] / k) for k in (1, 3, 12, 72, 288)]
            + [clock(when)]
        ).astype("f")
    return output


def trainset(period, lex, controls, extended=False, step=300):
    start, end = interval(period, -2), interval(period, 0)
    rows = {}
    for a in producers(period):
        part = issue(development(period, a), start, end, step, lex, controls, extended)
        for k, v in part.items():
            rows.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in rows.items()}


def evaluation(period, role, lex, controls, extended=False, step=3600):
    assets, start, end = definition(period, role)
    rows = {}
    for a in assets:
        stream = inputs(period, role, a)
        part = issue(stream, start, end, step, lex, controls, extended)
        for k, v in part.items():
            rows.setdefault(k, []).append(v)
    t = rows.pop("t")[0]
    return dict(t=t, assets=np.asarray(assets), **{k: np.stack(v, axis=1) for k, v in rows.items()})


def fitted(d, task, prior=PRIOR, details=None):
    state, j, cut = TASKS[task]
    y = d["y"][:, j] > cut
    bins = {name: d[name].astype("i") for name in ALL}

    def estimate(ix, k, ref, w):
        n = np.bincount(ix, minlength=k)
        yes = np.bincount(ix, weights=y, minlength=k)
        p = np.divide(
            yes + w * ref, n + w, out=np.broadcast_to(ref, (k,)).astype("d", copy=True), where=n + w > 0
        )
        return n, yes, p

    out = {}
    for name, code in bins.items():
        n, yes, p = estimate(code, 32, y.mean(), 0)
        out[name] = p
        if details is not None:
            details[name] = np.stack([n, yes, p], axis=1)
    for name, code in bins.items():
        if name == state:
            continue
        ix = 32 * bins[state] + code
        n, yes, p = estimate(ix, 1024, np.repeat(out[state], 32), prior)
        key = state + "+" + name
        out[key] = p.reshape(32, 32)
        if details is not None:
            details[key] = np.stack([n, yes, p], axis=1).reshape(32, 32, 3)
    return out


def infer(d, tables):
    result = {}
    for name, arr in tables.items():
        keys = tuple(d[key] for key in name.split("+"))
        result[name] = arr[keys]
    return result


def run(period):
    out = PATH / period
    if (out / "client.npz").exists() and (out / "sender.npz").exists():
        return
    lex = vocab(period)
    controls = load(period)
    train = trainset(period, lex, controls)
    tables = {}
    for task in TASKS:
        report = {}
        tables[task] = fitted(train, task, details=report)
        save(out / (task + "-law.npz"), **report)
        for n in (0, 32, 512):
            key, j, threshold = TASKS[task]
            extra = fitted(train, task, prior=n)
            tables[task + "_" + str(n)] = {
                k: v
                for k, v in extra.items()
                if k
                in (
                    key + "+word",
                    key + "+shape",
                    key + "+vol",
                    key + "+ratio",
                    key + "+risk",
                    key + "+count",
                )
            }
    for role in ("sender", "client"):
        test = evaluation(period, role, lex, controls)
        pred = {}
        for name, table in tables.items():
            pred.update({name + "__" + k: v.astype("f") for k, v in infer(test, table).items()})
        save(out / f"{role}.npz", **test, **pred)
        print(period, role, len(train["t"]), test["y"].shape, flush=True)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    opt = argparse.ArgumentParser()
    opt.add_argument("periods", nargs="*")
    a = opt.parse_args()
    with threadpool_limits(2):
        for period in a.periods or PERIODS + ["blind"]:
            run(period)
