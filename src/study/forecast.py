"""Forecast production for matched, time-ordered panels.

Current-period labels only enter attach() and score_curves(). Exports are
compact decision records, with a separate full set of distributions for
scenario replay. All correction and compression controls fit on earlier data.
"""

from __future__ import annotations
from pathlib import Path
import sys, json, time, gc, argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from threadpoolctl import threadpool_limits

from engine.market import GATE, ROOT, BASE, NEW, CACHE, SOURCE, utc, save
from engine.fields import values, series
from engine.runtime import Engine
from engine.codec import GRID, AT, forecast, assign, encode, decode, twcrps, quantile
from engine.revision import Revision, features
from engine.relay import signals, common
from engine.common_word import CommonWord, revise
from exp.window import PATH, PERIODS
from exp.message_controls import bits
from exp import byte_controls, public_controls, free_controls
from field_words import Engine as FieldEngine
from study.evidence import inputs, panel, past, LogHAR
from study.decisions import sizes

STORE = CACHE / "evaluation"
HARS = ("level", "minute", "loghar", "loghar_count")


def read(file):
    return json.loads(Path(file).read_text())


def regression(period):
    file, last, end = past(period)
    with np.load(file) as z:
        x = z["x"]
        t = z["t"]
        y = z["y"][:, :, 0]
        names = list(z["names"])
    return {f"ols_{k}": LogHAR(x, y, names, t, last, end, k) for k in HARS}


def probability(data):
    """Keep the single-threshold controls cheap. Do not round before applying a threshold."""
    return {k: np.asarray(z, dtype="f") for k, z in data.items()}


def auxiliary(period, sets, extended=True):
    # Tree training and the two location fits never need current outcomes.
    import exp.residual_checks

    if period == "blind":
        model = FieldEngine(ROOT / "src/field_words" / "weights")
    else:
        model = FieldEngine(PATH / period / "errors")
    x = np.vstack([m["aux"].reshape(-1, 75) for m in sets])
    group = len(x) // len(sets)
    allscores = {}
    if extended:
        if period == "blind":
            import field_words.train as f

            aux, y, _ = f.build()
            train_time = f.ORIGIN
        else:
            with np.load(PATH / period / "train.npz") as z:
                aux, y, train_time = z["aux"], z["y"], z["t"]
        probs = exp.residual_checks.predict(model, aux, y, x, train_time)
        allscores.update({"test_" + k: v for k, v in probs.items()})
        del aux, y
        gc.collect()
    for j, m in enumerate(sets):
        sl = slice(j * group, (j + 1) * group)
        cuts = {k: np.asarray(v[sl], dtype="f") for k, v in allscores.items()}
        # Bounded chunks prevent the six hard and soft distributions from dominating memory.
        raw = x[sl]
        batches = [model.matrix(seg) for seg in np.array_split(raw, 8)]
        out = {k: np.concatenate([p[k] for p in batches]).astype("f") for k in batches[0]}
        ids = out.pop("error_ids").astype("u1")
        del batches
        yield out, cuts, ids
        del out


def lagged_signals(period, t, hs):
    lag = np.arange(t[0] - 86400, t[0], 3600)
    prev = []
    for sym in BASE:
        b, clock, u = inputs(period, "sender", sym)
        if period == "blind":
            # Only the lag placebo needs observations before the first calendar day.
            z, stamp, _ = series(sym)
            b = np.vstack([z[-288:], b])
            clock = np.r_[stamp[-288:], clock]
        idx = np.searchsorted(clock, lag)
        if idx[0] < 287 or not np.array_equal(clock[idx], lag):
            raise ValueError("lag history insufficient")
        mat, names, _ = values(b, clock, u)
        prev.append(signals(mat[idx], names))
    complete = np.concatenate([np.stack(prev, axis=1), hs], axis=0)
    return {d: complete[24 - d : len(complete) - d] for d in (1, 24)}


def shared(period, sender, d, law):
    cfg = PATH / period
    comm = CommonWord(cfg / "market.json" if period != "blind" else ROOT / "src/relay" / "market.json")
    h = signals(sender["x"], list(sender["names"]))
    c = signals(d["x"], list(d["names"]))
    tm = d["t"]
    # Receiver forecasts are evaluated on the same grid as every local method.
    base = law.reshape(len(tm), len(d["assets"]), -1)
    q = comm.evaluate(h, c, tm, base[..., AT])
    idx = q.pop("message")
    full = comm.evaluate(h, c, tm, base, details=False)
    full.pop("message")
    comparisons = {k: z for k, z in q.items() if k not in full}
    stronger = read(cfg / "public.json")
    old = lagged_signals(period, tm, h)
    pub = stronger["control"]
    ids = public_controls.encode(pub, h, tm, old)
    if not np.array_equal(idx, ids["full"]):
        raise ValueError("public and main 8-word version disagree")
    for name, v in ids.items():
        if name == "full":
            continue
        if name in ("public40", "public15", "market_rv", "btceth_stack", "word_emp"):
            full["pub_" + name] = public_controls.receive(pub, name, v, c, tm, base)
        else:
            comparisons["pub_" + name] = public_controls.receive(pub, name, v, c, tm, base[..., AT])
    comparisons["three_bits"] = revise(q["silence"], np.asarray(stronger["rules"])[bits(h)])
    for key, spec in stronger["free"].items():
        updates = free_controls.evaluate(spec, h, c, tm, base[..., AT])
        for name, z in updates.items():
            comparisons[key + "_" + name] = z
    codes = {
        "message": idx,
        "state": comm.state(h, tm),
        "common": common(h),
        "sender": h,
        "receiver": c,
        **{"id_" + k: v for k, v in ids.items()},
    }
    return (
        {k: v.reshape(-1, len(GRID)) for k, v in full.items()},
        {k: v.ravel() for k, v in comparisons.items()},
        codes,
    )


def revision(period, x, model, law):
    path = PATH / period
    z = forecast(model.models["trade"], x, model.names)
    h, names = features(x, model.names, z)
    curves = {}
    for key in ["r8", "sham", "shape", "plain", "event"]:
        spec = Revision(path / (key + ".json"))
        if names != spec.meta["columns"]:
            raise ValueError("inconsistent signal names")
        out = spec.predict(h, law)
        if key == "r8":
            ids = out["revision_ids"]
            curves.update({k: out[k] for k in ("revision", "unbinned")})
        else:
            curves["revision_" + key] = out["revision"]
    return curves, ids


def alternative_books(period, law):
    file = PATH / period / "budget.json"
    if not file.exists():
        raise FileNotFoundError("prepare equal-rate controls before the study")
    allbooks = read(file)
    for code, book in allbooks.items():
        enc = encode if code in ("no_guard", "one_prob") else byte_controls.encode
        lookup = enc(book, law)
        yield "byte_" + code, lookup.astype("u1"), decode(book, lookup).astype("f")


def score_curves(pred, obs, source):
    out = {}
    y = obs.ravel()
    for name, law in pred.items():
        flat = law.reshape(-1, len(GRID))

        def each(i):
            a = flat[i : i + 2048]
            v = y[i : i + 2048]
            r = dict(
                crps=twcrps(a, v, 0.0),
                tail=twcrps(a, v, 1.0),
                p90=quantile(a, 0.9),
                median=quantile(a, 0.5),
                weight=sizes(a),
            )
            orig = source[i : i + 2048].astype("d")
            r["distort"] = np.square(a - orig)[:, :-1] @ np.diff(GRID)
            return r

        z = [each(i) for i in range(0, len(y), 2048)]
        for k in z[0]:
            out[f"{k}__{name}"] = np.concatenate([m[k] for m in z]).reshape(obs.shape).astype("f")
    return out


def attach(period, d, role, primary, candidates, scalar, codes, dest):
    t = d["t"]
    y = d["y"][:, :, 0] / GATE
    labels = {
        k: d[k]
        for k in (
            "t",
            "assets",
            "u",
            "minute",
            "five",
            "drawdown",
            "width",
            "low",
            "high",
            "net",
            "activity",
            "notional",
            "returns",
        )
    }
    labels.update(
        y=y,
        ratio=primary["ratio"].reshape(y.shape),
        count_hour=d["x"][:, :, list(d["names"]).index("count12")] * d["u"][None, :, 2] * 12,
        rv_hour=d["x"][:, :, list(d["names"]).index("rv12")] / GATE,
    )
    stats = score_curves(candidates, y, candidates["trade"])
    probs = {**scalar, **{k: v[:, AT] for k, v in candidates.items()}}
    frame = {k: np.asarray(z).reshape(y.shape) for k, z in probs.items()}
    if any(not np.isfinite(p).all() or p.min() < -1.0e-6 or p.max() > 1.000001 for p in frame.values()):
        raise ValueError("unexpected probabilities")
    if period == "blind":
        keep = (
            "trade",
            "word",
            "candle",
            "har",
            "error_mix",
            "revision",
            "community",
            "independent",
            "silence",
            "exact",
            "pub_public40",
            "pub_market_rv",
        )
        save(
            dest / f"{role}-laws.npz",
            **{k: z.reshape(*y.shape, -1) for k, z in candidates.items() if k in keep},
        )
    save(dest / f"{role}-diagnostics.npz", **stats)
    save(dest / f"{role}-states.npz", **codes)
    save(dest / f"{role}.npz", **labels, **{"p__" + k: v for k, v in frame.items()})
    print(
        "written",
        period,
        role,
        "n",
        y.size,
        "probabilities",
        len(frame),
        "curves",
        len(candidates),
        flush=True,
    )


def make(period, extended=True):
    out = STORE / period
    if all((out / (k + ".npz")).exists() for k in ("client", "sender")):
        return
    model = Engine(None if period == "blind" else PATH / period / "models")
    print("fold", period, flush=True)
    sets = [panel(period, name) for name in ("sender", "client")]
    linear = regression(period)
    for (laws, scalar, groups), d, role in zip(
        auxiliary(period, sets, extended), sets, ("sender", "client")
    ):
        x = d["x"].reshape(-1, len(model.names))
        n = len(d["assets"])
        if list(d["names"]) != model.names:
            raise ValueError("input feature names differ")
        direct = model.run(x)
        pred = direct["curves"]
        pred.update(laws)
        pred.update({k: reg.predict(x) for k, reg in linear.items()})
        scalar["simple"] = direct["simple"]
        ids = dict(
            error=groups.reshape(-1, n, groups.shape[-1]), distribution=direct["ids"].reshape(-1, n)
        )
        R, idx = revision(period, x, model, pred["trade"])
        pred.update(R)
        ids["revision"] = idx.reshape(-1, n)
        if role == "client":
            extra, p, codes = shared(period, sets[0], d, pred["trade"])
            pred.update(extra)
            scalar.update(p)
            ids.update(codes)
        for name, idx, z in alternative_books(period, pred["trade"]):
            pred[name] = z
            ids[name] = idx.reshape(-1, n)
        scalar["byte_gate"] = byte_controls.q8(pred["trade"][:, AT]) / 255.0
        scalar["byte_cut"] = byte_controls.q8(pred["trade"][:, AT], True) / 255.0
        attach(period, d, role, direct, pred, scalar, ids, out)
        del pred, direct, scalar, x
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("periods", nargs="*")
    args = p.parse_args()
    with threadpool_limits(2):
        for period in args.periods or [*PERIODS, "blind"]:
            make(period)
