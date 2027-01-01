"""Forecast the same event with and without the chronology of word meanings.

The saved reader has 13 physical/trend coordinates, two 5-bit contexts, an
intercept and sparse frequency terms. The live function accepts closed blocks
only. It never fabricates label slots for observations still in the future.
"""

from __future__ import annotations
import sys, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.special import expit
from grammar import compact, trajectory as tr
from grammar.order import source, names, visible
from context.learn import interval, producers
from context import levels
from cohort.panel import store, periods, specs, lexicon
from language.lexicon import Lexicon
from language.tape import prepare
from development.source import historical
from engine.market import save, ROOT

LIVE = ROOT / "src/models" / "semantic.npz"
MAIN = ("w_ipd", "w_bag", "w_slope", "w_shuffle", "w_tuples", "vol_slope", "shape_slope")
EXTRA = ("vol_bag", "shape_bag")
LANGUAGE = ("w_last", "w_bag", "w_slope", "vol_slope", "shape_slope")


def training(group, m, lex, spec):
    symbols = producers(m)

    def earlier(s):
        if group == "early":
            return historical(group, m, s, "vocab")[0]
        return source(group, m, s)

    book = compact.book((earlier(s) for s in symbols), interval(m, -3), interval(m, -2), lex, spec)
    train, cuts = compact.gather(
        ((j, source(group, m, s), interval(m, -2), interval(m, 0)) for j, s in enumerate(symbols)),
        lex,
        spec,
    )
    return train, book, cuts


def destination(group, m, lex, spec, cuts):
    def records():
        for j, s in enumerate(names(group)):
            q = visible(group, m, s)
            if q is not None:
                yield (j, *q)

    return compact.gather(records(), lex, spec, cuts)[0]


def evaluate(d, book, cuts, test=None):
    data = {**{"book__" + k: v for k, v in book.items()}, **{"cuts__" + k: v for k, v in cuts.items()}}
    if test is None:
        modes = [(a, "brief") for a in MAIN if a not in ("w_tuples", "w_shuffle")]
        modes.extend((a, "lang") for a in LANGUAGE)
    else:
        modes = [(a, "brief") for a in MAIN + EXTRA]
    for name, kind in modes:
        tag, method = name.split("_")
        if kind == "lang":
            x, trans = tr.design(d, tag, book, method)
        else:
            x, trans = compact.design(d, book, tag, method)
        weights = tr.fit(x, d["y"])
        key = kind + "__" + name
        data["weights__" + key] = weights
        if trans:
            data["center__" + key], data["scale__" + key] = trans
        if test is not None:
            xx, _ = compact.design(test, book, tag, method, trans)
            data["p__" + name] = expit(xx @ weights[:-1] + weights[-1])
    return data


def run(group, m, live=False):
    path = LIVE if live else store(group) / m / "brief.npz"
    if path.exists():
        return
    lex = Lexicon() if m == "blind" else lexicon(group, m)
    spec = specs(group, m)
    train, book, cuts = training(group, m, lex, spec)
    if live:
        if m != "blind":
            raise ValueError(m)
        data = evaluate(train, book, cuts)
        save(path, **data, last=int(np.max(train["t"])) + 3900)
        print(path, flush=True)
        return
    out = destination(group, m, lex, spec, cuts)
    if np.max(train["t"]) + 3900 > np.min(out["t"]):
        raise ValueError("split violation")
    t, row = np.unique(out["t"], return_inverse=True)
    assets = names(group)

    def panel(x):
        v = np.full((len(t), len(assets)), np.nan)
        v[row, out["j"]] = x
        return v

    result = evaluate(train, book, cuts, out)
    save(
        path,
        t=t,
        assets=assets,
        outcome=panel(out["y"]),
        **{k: panel(v) if k.startswith("p__") else v for k, v in result.items()},
    )
    print("brief", group, m, len(out["t"]), flush=True)


def causal(raw, lex, spec, model):
    b, t, u = raw
    if len(b) < 72 or int(t[-1]) < int(model["last"]):
        raise ValueError("need six hours ending after the freeze")
    x, k, a, c = prepare(b, t, u)
    w, shape = lex.encode(x[-12:], k[-12:])[-2:]
    vol = levels.infer(spec["vol"], x[-12:])[0]
    r = levels.infer(spec["past"], x[-1:])[0]
    v = a[:, 0].astype(float)
    z = np.linalg.norm(v[-12:])
    h = np.linalg.norm(v[-72:]) / np.sqrt(6)
    speed = np.float32((z + 0.1) / (h + 0.1))
    short = np.float32(0 if z * z <= 1e-8 else (v[-1] / z) ** 2)
    hcode = 4 * np.searchsorted(model["cuts__speed"], speed) + np.searchsorted(
        model["cuts__short"], short
    )
    d = dict(r=r.astype("i4"), h=np.array([hcode]), w=w[None], shape=shape[None], vol=vol[None])
    for j, key in enumerate("ipd"):
        d[key] = c[None, -12:, j]
    return d


def read(d, model):
    book = {k[6:]: v for k, v in model.items() if k.startswith("book__")}
    result = {}
    for key, beta in model.items():
        if not key.startswith("weights__"):
            continue
        name = key[9:]
        kind, item = name.split("__")
        tag, method = item.split("_")
        trf = (model["center__" + name], model["scale__" + name]) if "center__" + name in model else ()
        if kind == "lang":
            x, _ = tr.design(d, tag, book, method, trf)
        else:
            x, _ = compact.design(d, book, tag, method, trf)
        result[name] = expit(x @ beta[:-1] + beta[-1])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="+", choices=["prepare", "client", "cohort", "early", "blind"])
    p.add_argument("--months", nargs="+")
    a = p.parse_args()
    with threadpool_limits(1):
        for g in a.groups:
            if g == "prepare":
                run("blind", "blind", True)
                continue
            for m in a.months or (["blind"] if g == "blind" else periods(g)):
                run(g, m)
