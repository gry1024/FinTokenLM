"""What can a continuous reader already predict?

Nested comparisons use the same examples, 120 rounds and 15 leaves. Every
code appended to a real-valued history is a single categorical variable.
X is the actual (standardized, clipped) input to the neural word encoder.
At inference W is a deterministic function of X. An improvement there can
only be a finite-sample or functional-form effect, not information gain.
"""

from __future__ import annotations
from pathlib import Path
import sys, gc

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import save
from context.learn import PATH, PERIODS, load, vocab
from context.readout import trainset, evaluation, TASKS
from context.score import panel, compare
from study.stats import write, holm

OPTIONS = (
    "levels",
    "levels+word",
    "levels+shape",
    "levels+ratio",
    "levels+risk",
    "levels+count",
    "levels+z",
    "candle",
    "x",
    "x+word",
    "x+shape",
    "x+ratio",
    "x+z",
    "x+levels",
    "x+levels+word",
)
PAIR = [("levels+word", "levels"), ("x+word", "x"), ("x+levels+word", "x+levels")]
MORE = [
    ("levels+word", "levels+shape"),
    ("levels+word", "levels+ratio"),
    ("levels+word", "levels+risk"),
    ("levels+word", "levels+count"),
    ("levels+word", "levels+z"),
    ("x+word", "x+shape"),
    ("x+word", "x+z"),
    ("levels+word", "x"),
    ("x", "candle"),
    ("x+word", "candle"),
]


def design(d, arm):
    blocks = []
    total = d["word"].size
    categories = []
    for key in arm.split("+"):
        if key in ("x", "levels", "candle", "z"):
            field = {"levels": "anchors", "candle": "k"}.get(key, key)
            blocks.append(d[field].reshape(total, -1))
        else:
            categories.append(sum(z.shape[1] for z in blocks))
            blocks.append(d[key].reshape(total, 1))
    return np.column_stack(blocks).astype("f", copy=False), categories


def experiments(period):
    import lightgbm as lgb

    results = PATH / period
    if all((results / f"{r}-tree.npz").exists() for r in ["sender", "client"]):
        return
    spec = load(period)
    lex = vocab(period)
    train = trainset(period, lex, spec, True, 1200)
    evaluation_data = {r: evaluation(period, r, lex, spec, True) for r in ["sender", "client"]}
    out = {r: {k: d[k] for k in ("t", "assets", "y")} for r, d in evaluation_data.items()}
    hp = dict(
        objective="binary",
        num_leaves=15,
        max_depth=5,
        learning_rate=0.052,
        min_data_in_leaf=130,
        lambda_l2=8.0,
        max_bin=63,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        seed=310,
        num_threads=2,
        histogram_pool_size=28,
    )
    for arm in OPTIONS:
        x, cat = design(train, arm)
        for key, (_, j, cut) in TASKS.items():
            dataset = lgb.Dataset(x, label=(train["y"][:, j] > cut).astype("f"), categorical_feature=cat)
            predictor = lgb.train(hp, dataset, num_boost_round=120)
            for role, d in evaluation_data.items():
                u, _ = design(d, arm)
                out[role][key + "__" + arm] = (
                    predictor.predict(u, num_threads=2).reshape(d["word"].shape).astype("f")
                )
            del predictor, dataset
        del x
        gc.collect()
    for name, data in out.items():
        save(results / f"{name}-tree.npz", **data)
    print("finished", period, len(train["t"]), flush=True)


def report(part, role):
    d = panel(part, role, "-tree")
    out = {}
    for key, (_, j, cut) in TASKS.items():
        store = out[key] = dict(models={}, pairs={})
        y = d["y"][:, :, j] / cut
        rates = {arm: d[key + "__" + arm] for arm in OPTIONS}
        store["models"] = {
            arm: dict(mean=v.mean(), brier=np.square(v.astype("d") - (y > 1.0)).mean())
            for arm, v in rates.items()
        }
        for arm, ref in PAIR + MORE:
            lines = store["pairs"][arm + "/" + ref] = compare(rates[arm], rates[ref], y, d)
            if (arm, ref) in PAIR:
                b = lines["brier"]
                print(
                    part,
                    role,
                    key,
                    arm,
                    ref,
                    "%.4f" % b["percent"],
                    np.round(b["blocks"]["168"]["percent"], 3),
                    flush=True,
                )
    stats = [out[key]["pairs"][a + "/" + b]["brier"] for key in TASKS for a, b in PAIR]
    for x, p in zip(stats, holm([z["blocks"]["168"]["p"] for z in stats])):
        x["holm"] = p
    write(PATH / f"{part}-{role}-tree.json", out)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(2):
        for p in PERIODS + ["blind"]:
            experiments(p)
        for part in ["history", "blind"]:
            for name in ["client", "sender"]:
                report(part, name)
