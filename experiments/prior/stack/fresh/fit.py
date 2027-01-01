"""Source-only preparation. No recipient tape or outcome is opened here."""

from pathlib import Path
import os
import argparse
import sys
import time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORK = HERE / "work"
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
import numpy as np
from classic.experiment import year
from classic.reader import logistic, residual_model, logit, market
from context.levels import infer as digit
from cohort import panel
from engine.market import BASE
from meaning.challenge.build import encode
from prior.classic.fit import infer
from prior.stack.next.fit import features

SOURCE = {"late":"cohort", "first":"early"}
CODES = {"last":"w", "shape":"shape", "ratio":"ratio", "hand":"hand"}


def train(source, month):
    """Reproduce next/fit.training. C uses precisely the original encoder."""
    path = WORK / (month + "-linear.npz")
    if path.exists():
        return
    begin, split, end = [panel.date(month, k) for k in (-2, -1, 0)]
    lex, specs = panel.lexicon(source, month), panel.specs(source, month)
    rows = []
    for name in BASE:
        tape = year(source, month, name, True)
        t = tape[1]
        ix = np.flatnonzero((t >= begin) & (t + 3900 <= end))
        row = features(tape, ix, lex, specs)
        row["hand"] = encode(tape, ix)[1][:, 0]
        rows.append(row)
    d = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
    x, y = d["z"][:, 2:5], d["target"] > 1
    beta, residual = residual_model(d, split)
    terms = dict(har=beta, residual=residual, n=len(y))
    for name in ("logit", *CODES):
        code = d[CODES[name]] if name in CODES else None
        terms["mu"], terms["sd"], terms[name] = logistic(x, y, code)
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, **terms)


def coefficients(month):
    with np.load(WORK / (month + "-linear.npz")) as f:
        linear = {k:(f["mu"], f["sd"], f[k]) for k in ("logit", *CODES)}
        return dict(har=(f["har"], f["residual"]), **linear)


def linear(tape, ix, lex, specs, fitted):
    row = market(tape, ix, lex, specs)
    at = row["at"][:, -1]
    code = dict(w=row["w"][at], shape=row["shape"][at],
                ratio=digit(specs["ratio"], row["x"][at])[0], hand=encode(tape, ix)[1][:, 0])
    x = row["z"][:, 2:5]
    prob = infer(fitted, x, code["w"])
    for name in ("shape", "ratio", "hand"):
        prob[name] = logit(fitted[name], x, code[name])
    for key, src in CODES.items():
        prob["id_" + key] = code[src].astype("u1")
    return prob


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", choices=SOURCE)
    arg = parser.parse_args()
    for group in [arg.group] if arg.group else SOURCE:
        source = SOURCE[group]
        for m in panel.periods(source):
            start = time.monotonic()
            train(source, m)
            print(source, m, round(time.monotonic() - start, 2), "s", flush=True)
