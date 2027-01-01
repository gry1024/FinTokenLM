"""Rolling source data for a pair of uses. All codebook fitting happens in month m-3."""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE.parent / "network"))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parent / "network") / _sub)) if (Path(HERE.parent / "network") / _sub).is_dir() else None
from panel import (
    H,
    BASE,
    CACHE,
    lexicon,
    specs,
    read,
    candle_sources,
    raw,
    settle,
    visible,
    periods as periods,
)
from engine.codec import assign
from language.tape import raw_features
from language.lexicon import project
from context.levels import score, encode
from dispatch.run import settle as harvest
from development.source import historical
from bridge import Contrast, shift, local
from impulse import estimate, exposure, scores
import quantizer as codec


def training_rows(group, m, vocab, lex, ctrl, s=None):
    """Use only issuable rows whose complete targets would have been known by the cutoff."""
    bank = []
    for sym in BASE:
        feed, ix = historical(group, m, sym, "vocab" if vocab else "train")
        b, t, u = feed
        sl = slice(ix[0] - 72, ix[-1] + 1)
        x = raw_features(b[sl], u)[0][ix - ix[0] + 72]
        p = score(ctrl["past"], x)
        h = ((x - lex["xmean"]) / lex["xsd"]).clip(-5, 5).astype("f")
        teacher = project(h, lex)
        z = ((teacher - lex["center"]) * lex["factor"]).astype("f")
        d = dict(
            level=encode(ctrl["past"], p),
            z=z,
            d=x[:, 4::16].mean(1, dtype=float),
            w=assign(z, lex["book"]).astype("u1"),
            shape=assign(h, lex["shape"]).astype("u1"),
        )
        if vocab:
            row = dict(**d, r=p, p=codec.teacher(teacher[:, codec.amplitude_indices(lex)], p))
        else:
            row = codec.calibration_payload(d, s)
            row["event"] = harvest(feed, t[ix])[1][:, 0]
        bank.append(row)
    return {k: np.concatenate([part[k] for part in bank]) for k in bank[0]}


def fit(group, m):
    lex, ctrl = lexicon(group, m).d, specs(group, m)
    v = training_rows(group, m, True, lex, ctrl)
    s = codec.learn(v["z"], v["d"], lex)
    codec.readers(v, s)
    s["vocab_rows"] = len(v["d"])
    del v
    calibration = training_rows(group, m, False, lex, ctrl, s)
    codec.calibrate(calibration, s)
    s["calibration_rows"] = len(calibration["level"])
    s["cuts"] = ctrl["past"]["cuts"]
    return s, lex, ctrl


def observed(group, m, s, stage):
    # Keep 168 earlier hourly rows as real warm-up, matching the existing network reader.
    pool = read(group, m, stage)
    d = candle_sources(group, m, stage)["plain"][H:].mean(2, dtype=float)
    t, n = d.shape
    z = pool["z"][H:].reshape(t * n, -1)
    values = dict(
        z=z,
        d=d.ravel(),
        level=pool["past"][H:].ravel(),
        w=pool["w"][H:].ravel(),
        shape=pool["shape"][H:].ravel(),
    )
    flat, b = codec.controls(values, s)
    ids = {k: v.reshape(t, n) for k, v in flat.items()}
    if not np.array_equal(codec.encode(z, s), ids["J32"].ravel()):
        raise ArithmeticError("different encoder")
    # Decode a continuous Z using the known R state, never the true unquantized level as an extra input.
    level = values["level"].reshape(t, n)
    pz = codec.decode_z(z, values["level"], s).reshape(t, n)
    return pool, dict(ids=ids, level=level, pz=pz, dhat=b.reshape(t, n), d=d)


def source_event(group, m, t):
    return np.stack([settle(raw(sym, group, m, True), t) > 1.0 for sym in BASE], axis=1)


def heldout_local(group, m, obs, s, lex, ctrl):
    valid = obs["valid"]
    level = np.zeros(valid.shape, "u1")
    physical = np.zeros(valid.shape)
    for j, sym in enumerate(obs["assets"]):
        take = valid[:, j]
        if not np.any(take):
            continue
        feed, _, _ = visible(group, m, str(sym))
        b, t, u = feed
        ix = np.searchsorted(t, obs["t"][take])
        sl = slice(ix[0] - 72, ix[-1] + 1)
        x = raw_features(b[sl], u)[0][ix - ix[0] + 72]
        level[take, j] = encode(ctrl["past"], score(ctrl["past"], x))
        physical[take, j] = x[:, 4::16].mean(1, dtype=float)
    z = obs["z"][valid]
    values = dict(
        z=z,
        w=assign(z, lex["book"]).astype("u1"),
        shape=assign(obs["x"][valid], lex["shape"]).astype("u1"),
        d=physical[valid],
    )
    ids = codec.controls(values, s)[0]
    pred = codec.predictions(level[valid], ids, codec.decode_z(z, level[valid], s), s)
    q = {}
    for k, p in pred.items():
        x = np.full(valid.shape, np.nan)
        x[valid] = p
        q[k] = x
    # Compare to the existing reader to catch local input drift. No values from this file enter training.
    prior = CACHE / "dispatch" / group / (m + ".npz")
    if prior.exists():
        with np.load(prior, allow_pickle=False) as old:
            if not np.array_equal(old["valid"], valid) or not np.array_equal(
                old["assets"], obs["assets"]
            ):
                raise ArithmeticError("dispatch shape")
            np.testing.assert_array_equal(old["code__w"][valid], ids["W"])
            np.testing.assert_array_equal(old["side"][..., 0][valid], level[valid])
            np.testing.assert_allclose(
                old["p__w_logistic"][..., 0][valid], q["W"][valid], rtol=0, atol=1e-6
            )
    return q


def cue(k, signals, s):
    if k == "Z":
        a = signals["dhat"]
    else:
        ids = signals["ids"][k]
        a = (s["direction_" + k][ids].astype(float) + 0.5) / 10 - 1.6
    # The fixed reader discards exactly H warm-up rows before fitting.
    return dict(plain=np.pad(a, ((H, 0), (0, 0)))[..., None])


def cross(fit, train, test, obs, s):
    """Frozen per-source codes, same linear network correction as in the direction comparison."""
    if "y" in obs or "event" in obs:
        raise ValueError("labels on crossed channel")
    model = Contrast(fit, obs)
    rate = np.pi / (np.sqrt(3) * model.e.std())
    pred = {"none": obs["p"]}
    extra = {}
    for key in (*codec.CODES, "Z"):
        mode = "fixed" if key == "Z" else "fixed5"
        w = estimate(model, cue(key, train, s), mode, None)
        market = scores(cue(key, test, s), mode, None, w)[H:].mean(1)
        discount = exposure(model, w)
        pred[key] = shift(obs["p"], market[:, None] - discount, rate)
        if key == "J32":
            extra = dict(
                correction=market,
                local=discount,
                rate=rate,
                lookup=s["direction_J32"].astype(float) * w["beta"][0] - w["level"],
            )
            # Check the actual shared integers against the per-code lookup read by all recipients.
            msg = extra["lookup"][test["ids"][key]].mean(1)
            np.testing.assert_allclose(msg, market, atol=1e-12, rtol=0)
            a = local(fit)
            s.update(
                cross_mu=a.mean(0),
                cross_sd=a.std(0).clip(0.015),
                cross_beta=w["local"],
                cross_lookup=extra["lookup"],
                cross_rate=rate,
            )
    return pred, extra
