"""Run a predeclared panel with no training on the test symbols. Writes small summaries only."""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from datetime import datetime, timezone

import numpy as np
from threadpoolctl import threadpool_limits

from sample import ROOT, CALIPERS, FIELDS, feed, markets, match, origins, panel
from probe import NAMES, Probe, difference, settle_counts, SMALL

KW = NAMES.index("W")
SUPPLEMENT = hashlib.sha256((ROOT / "补充.md").read_bytes()).hexdigest()
PLAN = hashlib.sha256((ROOT / "预设.md").read_bytes()).hexdigest()


def utc(t):
    return datetime.fromtimestamp(int(t), timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def profile(model, features, pred, t, i):
    w = int(features["W"][i])
    lexicon = model.lex.d
    fields = list(lexicon["fields"])
    return dict(
        t=int(t[i]),
        utc=utc(t[i]),
        codes={
            k: int(features[k][i])
            for k in ["I", "P", "D", "W", "shape", "vol", "count", "target", "equal"]
        },
        probabilities={k: round(float(pred[i, j]), 7) for j, k in enumerate(NAMES)},
        shrinkage=round(float(model.lam[0]), 7),
        adjustedW=round(float(pred[i, 0] + model.lam[0] * (pred[i, KW] - pred[i, 0])), 7),
        training=dict(
            vocabularyRows=int(lexicon["examples"][w]),
            readoutRows=int(model.support[w]),
            rawReadoutRate=round(float(model.rates[w]), 7),
            profile={
                key: round(float(lexicon["profile"][w, fields.index(key)]), 6)
                for key in ["amplitude12>1.3", "count3>1.0", "jump3>0.5"]
            },
        ),
    )


def best_case(m, s, model, features, pred, stamp, pairs, metrics):
    i, j = pairs.T
    delta = pred[i, KW] - pred[j, KW]
    eligible = np.flatnonzero(np.abs(delta) >= 0.03)
    if not len(eligible):
        return None, 0
    d = np.column_stack(
        [
            np.log(metrics[eligible, :4]) / np.log(CALIPERS[:4]),
            metrics[eligible, 4:] / CALIPERS[4:],
        ]
    )
    distances = (d * d).sum(1)
    k = np.argmin(distances)
    pair = pairs[eligible[k]]
    high, low = pair if delta[eligible[k]] > 0 else pair[::-1]
    example = dict(
        period=m,
        symbol=s + "USDT",
        score=float(distances[k]),
        match={key: round(float(x), 6) for key, x in zip(FIELDS, metrics[eligible[k]])},
        high=profile(model, features, pred, stamp, high),
        low=profile(model, features, pred, stamp, low),
    )
    return example, len(eligible)


def trace(b, t, origin):
    i = np.searchsorted(t, origin)

    def window(index):
        rows = b[index]
        return dict(
            trades=int(rows[:, 4].sum()),
            active=int(rows[:, 14].sum()),
            unchanged=int(rows[:, 14].sum() - rows[:, 15].sum()),
            changed=int(rows[:, 15].sum()),
            empty=int(len(rows) * 20 - rows[:, 14].sum()),
            cells=int(len(rows) * 20),
            rvBps=round(float(np.linalg.norm(rows[:, 11])), 5),
            netBps=round(float(rows[:, 0].sum()), 5),
        )

    out = dict(history=window(np.s_[i - 11 : i + 1]), future=window(np.s_[i + 2 : i + 5]))
    out["startUTC"] = utc(t[i] + 300)
    out["stopUTC"] = utc(t[i] + 1200)
    rows = b[i - 11 : i + 5]
    out["bars"] = dict(
        endMinute=np.arange(-55, 21, 5).tolist(),
        trades=rows[:, 4].astype(int).tolist(),
        changed=rows[:, 15].astype(int).tolist(),
        unchanged=(rows[:, 14] - rows[:, 15]).astype(int).tolist(),
        empty=(20 - rows[:, 14]).astype(int).tolist(),
        netBps=rows[:, 0].round(5).tolist(),
        cumulativeBps=rows[:, 0].cumsum().round(5).tolist(),
        rvBps=rows[:, 11].round(5).tolist(),
    )
    return out


def attach_outcomes(group, cases):
    """Only called after all case timestamps are locked by the fixed history-only ranking."""
    for e in cases:
        if e is None:
            continue
        b, t, u = feed(group, e["symbol"][:-4], e["period"])
        for key in ["high", "low"]:
            e[key].update(trace(b, t, e[key]["t"]))
        e["score"] = round(e["score"], 7)
    return cases


def scores(p, y, pairs, metrics, tally, lam):
    n = len(p)
    flat = difference(y)
    a, c = pairs.T
    dp = p[a] - p[c]
    da, dm = (y[a] - y[c]).T
    dy = da - dm
    activity = 0.5 * dp * da[:, None]
    price = -0.5 * dp * dm[:, None]
    cost = 0.25 * dp**2
    gain = activity + price - cost
    diff = np.abs(dp) > 1.0e-12
    sign = np.where(diff, np.sign(dp), 0.0)
    all_brier = p * p + (1.0 - 2.0 * p) * flat[:, None]
    strict = (metrics[:, :4] <= CALIPERS[:4] ** 0.75).all(1) & (
        metrics[:, 4:] <= 0.75 * CALIPERS[4:]
    ).all(1)
    chosen = np.abs(dp[:, KW]) >= 0.03
    scaled = p[:, :1] + lam * (p[:, [NAMES.index(k) for k in SMALL]] - p[:, :1])
    ds = scaled[a] - scaled[c]
    js = 0.5 * ds * dy[:, None] - 0.25 * ds**2
    bs = scaled**2 + (1.0 - 2.0 * scaled) * flat[:, None]
    # Probabilities differ due to the W field only in this arm, since IPD are exact.
    return dict(
        n=n,
        tally=tally,
        matched=len(a),
        strict=int(strict.sum()),
        eligible=int(chosen.sum()),
        event=flat.sum(),
        paired_event=flat[pairs].mean(1).sum(),
        J=gain.sum(0),
        J_strict=gain[strict].sum(0),
        A=activity.sum(0),
        M=price.sum(0),
        cost=cost.sum(0),
        absolute=all_brier.sum(0),
        paired=all_brier[pairs].mean(1).sum(0),
        changed=diff.sum(0),
        direction=sign.T @ dy,
        predicted=np.abs(dp).sum(0),
        selected_direction=np.sign(dp[chosen, KW]) @ dy[chosen],
        selected_predicted=np.abs(dp[chosen, KW]).sum(),
        selected_positive=int((np.sign(dp[chosen, KW]) * dy[chosen] > 1e-12).sum()),
        selected_equal=int((np.abs(dy[chosen]) < 1.0e-12).sum()),
        selected_J=gain[chosen, KW].sum(),
        metric_sum=metrics.sum(0),
        adjusted_J=js.sum(0),
        adjusted_absolute=bs.sum(0),
    )


def run(group):
    start = time.monotonic()
    all_cases, rows = [], []
    for mi, m in enumerate(panel.periods(group)):
        if mi % 3 == 0:
            all_cases.append(None)
        model = Probe(group, m)
        events = []
        n, matched, eligible = 0, 0, 0
        for s in markets(group):
            raw = feed(group, s, m)
            if raw is None:
                continue
            b, t, u = raw
            ix = origins(t, m)
            pairs, metrics, tally = match(b, t, u, ix)
            p, features = model.predict(b, t, u, ix)
            best, k = best_case(m, s, model, features, p, t[ix], pairs, metrics)
            if best is not None and (
                all_cases[-1] is None or best["score"] < all_cases[-1]["score"]
            ):
                all_cases[-1] = best
            events.append((s, b[:, 14:16].copy(), ix, p, pairs, metrics, tally))
            n += len(ix)
            matched += len(pairs)
            eligible += k
        for s, counts, ix, p, pairs, metrics, tally in events:
            y = settle_counts(counts, ix)
            result = scores(p, y, pairs, metrics, tally, model.lam)
            rows.append(
                dict(
                    m=m,
                    s=s,
                    fit_n=model.n,
                    scale_n=model.scale_n,
                    lam=model.lam,
                    code_n=model.special.n,
                    **result,
                )
            )
        print(
            group,
            m,
            "N",
            n,
            "paired",
            matched,
            "examples",
            eligible,
            "RSS(MiB)",
            resource.getrusage(0).ru_maxrss // 1024,
            "seconds",
            round(time.monotonic() - start, 1),
            flush=True,
        )
    payload = {k: np.asarray([row[k] for row in rows]) for k in rows[0]}
    np.savez_compressed(
        ROOT / f"{group}.npz",
        plan=PLAN,
        extra=SUPPLEMENT,
        names=np.array(NAMES),
        small=np.array(SMALL),
        **payload,
    )
    cases = attach_outcomes(group, all_cases)
    (ROOT / f"{group}_cases.json").write_text(
        json.dumps(cases, ensure_ascii=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["client", "cohort", "early"])
    with threadpool_limits(1):
        run(parser.parse_args().group)
