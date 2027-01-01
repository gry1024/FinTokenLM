"""Run a fixed December hour-head ensemble on a second venue's cached local tape."""

from __future__ import annotations

import os
import resource
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from engine.fields import series
from engine.market import GATE, CACHE
from engine.law import survival
from language.fit import SEEDS, ckpt, read
from language.lexicon import Lexicon
from language.model import mix, inputs
from language.stream import LENGTH, features
from language.tape import prepare
from study.venues import SYMBOLS, DIR, clock, units

ARMS = {
    "X": "raw",
    "T": "word",
    "T0": "base",
    "S": "shape",
    "Z": "soft",
    "K": "candle",
    "XW": "raw_word",
}


def data(scheme, lex):
    t = clock()
    per_market = []
    observed = []
    for symbol in SYMBOLS:
        b, stamp, ref = series(symbol, "blind")
        u = ref
        if scheme != "binance":
            with np.load(DIR / f"{symbol}-12.npz") as z:
                b, stamp, bad = z["b"], z["t"], z["bad"]
            if bad[1:].any() or not bad[0]:
                raise ValueError("The cached audit differs from the designated panel")
            if scheme == "activity":
                u = np.r_[ref[0], units(symbol)[1:]]
            elif scheme == "local":
                u = units(symbol)
        i = np.searchsorted(stamp, t)
        if (
            not np.array_equal(stamp[i], t)
            or i[0] < LENGTH + 11
            or not np.all(np.diff(stamp) == 300)
        ):
            raise ValueError("Need a complete 25h feature tape and simultaneous origins")
        # Encode closed history. No future or next-token labels enter the model.
        end = i[-1] + 1
        x, k, a, c = prepare(b[:end], stamp[:end], u)
        d = features(dict(x=x, k=k, a=a, c=c, t=stamp[:end]), lex)
        per_market.append(d)
        # Same bp threshold for both venues and all input-unit sensitivities.
        target = np.linalg.norm(b[i[:, None] + np.arange(2, 14), 11], axis=1)
        active = b[i[:, None] + np.arange(-11, 1), 14].sum(1)
        observed.append(
            dict(
                gate=GATE * ref[0],
                rv=target,
                active=active,
                idx=i,
                unit=u,
                threshold=GATE * ref[0] / u[0],
            )
        )
    o = {k: np.stack([r[k] for r in observed]) for k in observed[0]}
    matrices = {}
    for key in ("ids", "cal", "ac", "x", "k", "z"):
        mat = np.concatenate([v[key] for v in per_market])
        matrices[key] = torch.as_tensor(mat, dtype=torch.long if key == "ids" else None)
    offset = np.r_[0, np.cumsum([len(v["time"]) for v in per_market])[:-1]]
    ix = (o.pop("idx") + offset[:, None]).ravel()
    return matrices, torch.as_tensor(ix, dtype=torch.long), o


@torch.inference_mode()
def run_model(arm, tape, ix, threshold):
    lag = torch.arange(1 - LENGTH, 1, dtype=torch.long)
    fields = [k for k in inputs(arm) if k not in ("ac", "y")]
    output = []
    for seed in SEEDS:
        net = read(ckpt(arm, "fit", seed), "cpu")
        par = []
        for end in ix.split(64):
            rows = end[:, None] + lag
            d = {key: tape[key][rows] for key in fields}
            h, _ = net.encoder(d)
            theta = mix(net.hour(h[:, -1]), tape["ac"][end, net.scale], True)
            par.append(theta.cpu().numpy())
        p = survival(np.concatenate(par).reshape(len(SYMBOLS), -1, 5), np.log(threshold)[:, None])
        output.append(p.T)
    return np.stack(output).astype("f")


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    lex = Lexicon()
    result = dict(t=clock(), symbols=SYMBOLS, seeds=SEEDS)
    # Reuse the stored original market heads. One full recomputation of X
    # checks alignment between this CPU path and the original forecast file.
    with np.load(CACHE / "src/language/score/blind.npz") as z:
        if not np.array_equal(z["t"], result["t"]):
            raise ValueError("different issue grid")
        col = [list(z["symbols"]).index(s) for s in SYMBOLS]
        for name, arm in ARMS.items():
            par = z[arm + "_pars"].reshape(3, len(z["symbols"]), len(z["t"]), 5)
            p = survival(par[:, col], np.log(GATE)).transpose(0, 2, 1)
            result["binance_" + name] = p.astype("f")
    for scheme in ("binance", "bybit", "activity", "local"):
        tape, ix, obs = data(scheme, lex)
        result[scheme + "_unit"] = obs["unit"]
        if scheme in ("binance", "bybit"):
            result[scheme + "_rv"] = obs["rv"].T
            result[scheme + "_active"] = obs["active"].T.astype("u1")
        result["gate"] = obs["gate"]
        names = (
            list(ARMS) if scheme == "bybit" else ["X"] if scheme == "binance" else ["X", "T", "T0"]
        )
        for name in names:
            start = time.perf_counter()
            p = run_model(ARMS[name], tape, ix, obs["threshold"])
            if scheme == "binance":
                delta = np.abs(p - result["binance_X"])
                result["max_x_difference"] = delta.max()
            else:
                result[scheme + "_" + name] = p
            print(
                scheme,
                name,
                round(time.perf_counter() - start, 1),
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                "MiB",
                flush=True,
            )
        del tape
    np.savez_compressed(HERE / "records.npz", **result)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
