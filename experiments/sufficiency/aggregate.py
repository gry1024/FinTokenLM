"""Aggregate all predeclared reconstructions and terminal interventions, no outcome-based filtering."""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json

import numpy as np
from market import ROOT, job, panel, data, symbols, GROUPS
from spec import ALL, ARMS, MODELS, MASKS, ORDER
from language.tape import prepare


def shapley(loss):
    """Average loss reduction for restoring one group over all six permutations."""
    cols = loss[:, [ARMS.index(k) for k in MASKS]]
    phi = np.zeros((len(loss), 3))
    for order in ORDER:
        current = 0
        for item in order:
            nxt = current | (1 << item)
            phi[:, item] += cols[:, current] - cols[:, nxt]
            current = nxt
    return phi / len(ORDER)


def lexical(d, book):
    w = d["w"]
    c = d["code"]
    idx = np.arange(len(w))
    dist = np.empty_like(c, dtype=float)
    for i, k in enumerate(c.T):
        dist[:, i] = np.mean((book[k] - book[w]) ** 2, axis=1)
    exact = (c == w[:, None]).astype(float)
    soft = d["posterior"].astype(float)
    bits = -np.log2(soft[idx, :, w].clip(1.0e-12))
    return dict(
        dist=dist, exact=exact, bits=bits, dist_phi=shapley(dist), hit_phi=shapley(1.0 - exact)
    )


def outcomes(d, tr):
    for key in ["t", "asset", "w"]:
        if not np.array_equal(d[key], tr[key]):
            raise ValueError("different calendar or last token")
    p = tr["p"].astype(float)
    truth = (tr["y"] > 1).astype(float)
    probs = d["posterior"].astype(float)
    probs /= probs.sum(-1, keepdims=True)
    pred = np.column_stack(
        [p[np.arange(len(p))[:, None], d["code"]], (p[:, None, :] * probs).sum(-1)]
    )
    actual = pred[:, ARMS.index("AJF")]
    delta = pred - actual[:, None]
    brier = (pred - truth[:, None]) ** 2
    shift = np.abs(delta)
    correct = brier[:, ARMS.index("AJF")]
    return dict(
        pred=pred,
        brier=brier,
        difference=brier - correct[:, None],
        event=truth,
        correction=delta,
        absolute=shift,
        squared=delta**2,
        displaced=(shift > 0.01).astype(float),
        brier_phi=shapley(brier),
        absolute_phi=shapley(shift),
    )


def case(g, m, d, lex, truth):
    j = int(d["case_asset"])
    s = symbols(g)[j]
    row = np.flatnonzero((d["asset"] == j) & (d["t"] == d["case_stamp"]))[0]
    (b, t, u), ix = data(g, s, m)
    end = np.searchsorted(t, d["case_stamp"])
    x, k, a, c = prepare(b, t, u)
    predicted = d["case_x"] * lex.d["xsd"] + lex.d["xmean"]

    def measure(k):
        idx = [1, 3, 6, 12].index(k) * 16
        z = b[end - k + 1 : end + 1]
        volatility = np.linalg.norm(z[:, 11])

        def fields(values):
            v = values[idx : idx + 16]
            length = (np.exp(v[7]) * (volatility / np.sqrt(k) + 0.1 * u[0]) - 0.1 * u[0]) * k
            return dict(
                coverage=float(v[11]),
                changes=float(v[13]),
                pathBps=float(length),
                reversal=float(v[12]),
                maxJumpBps=float(v[14] * (volatility + 0.10 * u[0])),
                pressure=float(v[9]),
            )

        return dict(
            minutes=k * 5,
            slots=20 * k,
            active=int(z[:, 14].sum()),
            changed=int(z[:, 15].sum()),
            trades=int(z[:, 4].sum()),
            rvBps=volatility,
            netBps=float(z[:, 0].sum()),
            actual=fields(x[end]),
            imputed=fields(predicted),
        )

    z = dict(
        period=m,
        symbol=s + "USDT",
        t=int(t[end]),
        utc=datetime.fromtimestamp(int(t[end]), timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        confidence=float(d["confidence"]),
        true=int(d["w"][row]),
        IPD=c[end - 11 : end + 1].tolist(),
        Kprice=int(d["Kprice"][row]),
        Kflow=int(d["Kflow"][row]),
        codes=dict(zip(ARMS, d["code"][row].tolist())),
        history=[measure(k) for k in [1, 3, 6, 12]],
        kvPosterior=d["posterior"][row, MODELS.index("KV")].tolist(),
    )
    if truth:
        z.update(
            probabilities=dict(zip(ALL, truth["pred"][row].tolist())),
            crossed=bool(truth["event"][row]),
        )
    return z


def compact(x, dec=8):
    if isinstance(x, dict):
        return {k: compact(v, dec) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [compact(v, dec) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), dec)
    return x


def run(group):
    cases = []
    summary = []
    max_delta = 0.0
    for mi, m in enumerate(panel.periods(group)):
        if mi % 3 == 0:
            cases.append(None)
        with np.load(job(group, m, "lexical")) as z:
            d = dict(z)
        lex = panel.lexicon(group, m)
        values = lexical(d, lex.d["book"])
        with np.load(job(group, m, "teacher")) as z:
            truth = outcomes(d, z)
            max_delta = max(
                max_delta, float(np.abs(z["issued"] - truth["pred"][:, ARMS.index("AJF")]).max())
            )
        values.update(truth)
        if cases[-1] is None or d["confidence"] > cases[-1]["confidence"]:
            cases[-1] = case(group, m, d, lex, truth)
        for j in np.unique(d["asset"]):
            select = d["asset"] == j
            summary.append(
                dict(
                    m=m,
                    s=symbols(group)[j],
                    n=int(select.sum()),
                    **{k: v[select].sum(0) for k, v in values.items()},
                )
            )
    out = {k: np.asarray([row[k] for row in summary]) for k in summary[0]}
    np.savez_compressed(ROOT / f"{group}.npz", max_delta=max_delta, **out)
    (ROOT / f"{group}_cases.json").write_text(
        json.dumps(compact(cases), separators=(",", ":")) + "\n"
    )
    n = int(out["n"].sum())
    print(group, n, max_delta, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("groups", nargs="+", choices=GROUPS)
    for g in a.parse_args().groups:
        run(g)
