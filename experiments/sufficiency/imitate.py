"""Reconstruct the last word without training on any downstream target."""

from __future__ import annotations

import argparse
import resource
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import softmax

from market import BASE, panel, data, history, symbols, job
from language.lexicon import project
from language.tape import rolling, maximum, raw_features
from engine.codec import assign

from spec import MODELS, CHANNELS, columns, MASKS, EXTRA, KNOWN_KV, KNOWN_K, ARMS


def symbols_input(ids, ix, lex):
    """Only the 12 observed triplets and the shared training dictionary."""
    v = lex.amp[ids[:, 0]]
    n = lex.rate[ids[:, 1]]
    trend = lex.d["body"].mean(1)[ids[:, 2]]
    jump = ids[:, 2] >= 7
    sv = np.log(0.05 + v)
    sn = np.log(0.10 + n)
    each = np.column_stack([sv, sn, trend, jump, v == 0, n == 0]).astype("f")
    lag = ix[:, None] + np.arange(-11, 1)
    rows = [each[lag].reshape(len(ix), -1)]
    for k in [1, 3, 6, 12]:
        vol = np.sqrt(rolling(v * v, k).clip(0))
        turn = np.arcsinh(rolling(trend * v, k) / (0.10 + vol))
        group = np.column_stack(
            [
                np.log(0.06 + vol / np.sqrt(k)),
                np.log(0.10 + rolling(n, k) / k),
                maximum(sv, k),
                maximum(sn, k),
                turn,
                np.abs(turn),
                rolling(jump, k) / k,
                rolling(v, k) / (0.10 + vol),
            ]
        )
        rows.append(group[ix].astype("f"))
    return np.column_stack(rows)


def candle_input(bar, u, ix, k):
    """First 11 fields are reconstructable from ordinary closed Binance minute bars."""
    if bar.shape[1] != 11:
        raise ValueError("only a minute-bar view is permitted")
    relative = bar[:, :4] / u[0]
    window = np.column_stack(
        [
            np.arcsinh(relative[:, 0]),
            np.log(0.05 + relative[:, 1:]),
            np.log(0.1 + bar[:, 4] / u[2]),
            np.log(0.1 + bar[:, 5] / u[1]),
            bar[:, 6:9],
            np.arcsinh(bar[:, 9] / u[0]),
            bar[:, 10],
        ]
    )
    lags = ix[:, None] + np.arange(-11, 1)
    regular = np.column_stack([k[ix], window[lags].reshape(len(ix), -1)])
    rvh = np.sqrt(rolling(relative[:, 3] ** 2, 12)[ix].clip(0) / 12)
    rvq = np.sqrt(rolling(relative[:, 3] ** 2, 3)[ix].clip(0) / 3)
    cash = rolling(bar[:, 5], 12)[ix]
    net = rolling(bar[:, 5] * bar[:, 6], 12)[ix]
    n = rolling(bar[:, 4], 12)[ix]
    orders = np.column_stack([(cash / u[1] + 0.1) / (n / u[2] + 0.1), net / (cash.clip(1e-8))])
    price = np.column_stack([rvh, (rvq + 0.06) / (rvh + 0.06)])
    return regular.astype("f"), price, orders


def observe(observations, ix, lex):
    b, t, u = observations
    x, k, c, w = history(observations, ix, lex)
    bar = b[:, :11]
    regular, price, orders = candle_input(bar, u, ix, k)
    lag = ix[:, None] + np.arange(-11, 1)
    return dict(
        IPD=symbols_input(c, ix, lex),
        bars=regular,
        Kprice=price,
        Kflow=orders,
        exact=np.log(0.06 + b[lag, 11] / u[0]).astype("f"),
        prior=w[ix[:, None] + np.arange(-3, 0)],
        target=((x[ix] - lex.d["xmean"]) / lex.d["xsd"]).clip(-5, 5),
        w=w[ix],
    )


def known(observations, ix, lex):
    b, t, u = observations
    # Omit all six hidden fields at all four scales, *before* passing through the encoder.
    public = np.zeros_like(b)
    public[:, :12] = b[:, :12]
    x = raw_features(public, u)[0][ix]
    return ((x - lex.d["xmean"]) / lex.d["xsd"]).clip(-5, 5)


def cut(kind, row):
    return [np.quantile(row[:, j], np.arange(1, k) / k) for j, k in enumerate([8, 4])]


def hand(row, cuts):
    return 4 * np.searchsorted(cuts[0], row[:, 0]) + np.searchsorted(cuts[1], row[:, 1])


def fit_scalers(d):
    stats = {}
    for key in ["IPD", "bars", "exact"]:
        x = d[key]
        stats[key] = (
            x.mean(0, dtype="d").astype("f"),
            x.std(0, dtype="d").clip(1e-5).astype("f"),
        )
    for key in ["Kprice", "Kflow"]:
        stats[key] = cut(key, d[key])
    return stats


def transform(d, stats):
    result = {}
    for key in ["IPD", "bars", "exact"]:
        mu, sd = stats[key]
        z = d[key].copy()
        z -= mu
        z /= sd
        np.clip(z, -5.0, 5.0, out=z)
        result[key] = torch.from_numpy(z)
    lookup = np.eye(32, dtype="f")
    for key in ["Kprice", "Kflow"]:
        result[key] = torch.from_numpy(lookup[hand(d[key], stats[key])])
    result["prior"] = torch.from_numpy(lookup[d["prior"]].reshape(len(d["prior"]), -1))
    return result


def fit(g, m, lex):
    parts = [observe(*data(g, s, m, training=True), lex) for s in BASE]
    rows = {k: np.concatenate([a[k] for a in parts]) for k in parts[0]}
    del parts
    stats = fit_scalers(rows)
    inputs = transform(rows, stats)
    x = torch.from_numpy(rows["target"])
    w = torch.as_tensor(rows["w"], dtype=torch.long)
    del rows
    models = {}
    for key in MODELS:
        torch.manual_seed(741)
        features = [inputs[f] for f in ["IPD"] + EXTRA[key]]
        model = nn.Sequential(
            nn.Linear(sum(a.shape[1] for a in features), 96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 96),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.0035, weight_decay=0.02)
        for lr in [0.0035, 0.003, 0.002, 0.0015, 0.001, 0.0005]:
            opt.param_groups[0]["lr"] = lr
            for ix in torch.randperm(len(x)).split(1024):
                out = model(torch.cat([v[ix] for v in features], -1))
                loss = F.mse_loss(out[:, :64], x[ix]) + F.cross_entropy(out[:, 64:], w[ix])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        models[key] = model.eval()
    return models, stats


def code(x, lex):
    d = lex.d
    z = ((project(x, d) - d["center"]) * d["factor"]).astype("f")
    return assign(z, d["book"]).astype("u1")


@torch.inference_mode()
def predict(observations, ix, lex, models, stats):
    d = observe(observations, ix, lex)
    truth = d["target"]
    visible = known(observations, ix, lex)
    inputs = transform(d, stats)
    hard = {}
    probs = {}
    for key in MODELS:
        out = models[key](torch.cat([inputs[k] for k in ["IPD"] + EXTRA[key]], -1)).numpy()
        pred = out[:, :64].clip(-5.0, 5.0)
        if key == "K":
            pred[:, KNOWN_K] = visible[:, KNOWN_K]
        if key in ["KV", "old"]:
            pred[:, KNOWN_KV] = visible[:, KNOWN_KV]
        if key == "KV":
            ref = pred
        hard[key] = code(pred, lex)
        probs[key] = softmax(out[:, 64:], axis=1)
        hard["top_" + key] = probs[key].argmax(1)
    for indicator in MASKS[1:]:
        reconstructed = ref.copy()
        for name in indicator:
            js = columns(CHANNELS[name])
            reconstructed[:, js] = truth[:, js]
        hard[indicator] = code(reconstructed, lex)
    if np.any(hard["AJF"] != d["w"]):
        raise ValueError("restored tokens differ")
    out = dict(
        w=d["w"],
        code=np.column_stack([hard[k] for k in ARMS]).astype("u1"),
        Kprice=hand(d["Kprice"], stats["Kprice"]).astype("u1"),
        Kflow=hand(d["Kflow"], stats["Kflow"]).astype("u1"),
        posterior=np.stack([probs[k] for k in MODELS], axis=1),
    )
    return out, ref


def apply(g, m, lex, models, stats):
    path = job(g, m, "lexical")
    path.parent.mkdir(exist_ok=True)
    parts = []
    top = None
    for j, s in enumerate(symbols(g)):
        obj = data(g, s, m)
        if obj is None:
            continue
        obs, ix = obj
        b, t, u = obs
        out, ref = predict(obs, ix, lex, models, stats)
        out.update(t=t[ix], asset=np.full(len(ix), j, "i2"))
        parts.append(out)
        confidence = out["posterior"][:, MODELS.index("KV"), :].max(1)
        guesses = out["code"][:, ARMS.index("top_KV")]
        candidates = np.flatnonzero(
            (b[ix, 11] > 1e-7 * u[0]) & (b[ix, 4] > 0) & (guesses != out["w"])
        )
        if len(candidates):
            pick = candidates[confidence[candidates].argmax()]
            if top is None or confidence[pick] > top[0]:
                top = (confidence[pick], j, t[ix[pick]], ref[pick])
    entry = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez(
        path, **entry, confidence=top[0], case_asset=top[1], case_stamp=top[2], case_x=top[3]
    )


def run(groups):
    start = time.monotonic()
    order = sorted(set(m for g in groups for m in panel.periods(g)), reverse=True)
    for m in order:
        tasks = [g for g in groups if m in panel.periods(g) and not job(g, m, "lexical").exists()]
        if not tasks:
            continue
        lex = panel.lexicon(tasks[0], m)
        models, stats = fit(tasks[0], m, lex)
        for g in tasks:
            apply(g, m, lex, models, stats)
        print(
            "imitate",
            m,
            tasks,
            "rss",
            resource.getrusage(0).ru_maxrss // 1024,
            "elapsed",
            round(time.monotonic() - start, 2),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+", choices=["client", "cohort", "early"])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(parser.parse_args().groups)
