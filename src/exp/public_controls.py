"""Three-bit public market broadcasts. No evaluation labels or network access.

Training arrays are [time, sender, 15], UTC seconds and realized sender tail ranks.
A recipient uses its own [time, recipient, 15] history, local probabilities, clock,
a fixed model and one integer per origin. No receiver data enters calibration.
"""

from __future__ import annotations
import numpy as np
from scipy.special import ndtri
from engine.common_word import PROB, assign, curves, revise, shifted
from engine.relay import common, hour, lognorm, normalize
from exp.common_fit import compress, learn
from exp.relay_fit import ridge, scale


def _signals(h, assets):
    market = common(h)
    ix = [list(assets).index(a) for a in ("BTC", "ETH")]
    large = common(h[:, ix])
    # down is minus the sign, so unchanged assets are not counted as declines.
    breadth = (h[:, :, ::3] > 0).mean(axis=1)
    pressure = market[:, 1::3].mean(axis=1)
    down = market[:, ::3].mean(axis=1)
    level = market[:, 2::3].mean(axis=1)
    return {
        "pressure_index": ((pressure + down) / 2)[:, None],
        "three_means": np.column_stack([pressure, down, level]),
        "btceth_stack": h[:, ix].reshape(len(h), -1),
        # Public indices at each of five horizons: BTC/ETH selling pressure,
        # the fraction of declining coins, and median normalized log RV.
        "public15": np.column_stack([large[:, 1::3], breadth, market[:, 2::3]]),
        "public40": np.column_stack([h[:, ix].reshape(len(h), -1), breadth, market[:, 2::3]]),
        "market_rv1h": market[:, 8:9],
        "market_rv": market[:, 2::3],
        "btceth_rv": large[:, 2::3],
        "btceth": large,
        "btc": h[:, ix[0]],
        "eth": h[:, ix[1]],
        "breadth1h": breadth[:, 2:3],
        "breadth": breadth,
        "pressure1h": market[:, 7:8],
        "pressure": market[:, 1::3],
        "direction": market[:, np.arange(15) % 3 != 2],
        "simple1h": market[:, 6:9],
        "full": market,
    }


def lagged(h, t, query, hours):
    """Retrieve a sender observation from exactly the specified earlier origin."""
    wanted = np.asarray(query) - hours * 3600
    j = np.searchsorted(t, wanted)
    if hours <= 0 or (j >= len(t)).any() or not np.array_equal(np.asarray(t)[j], wanted):
        raise ValueError("supply a complete prior clock, with no carry-forward")
    return np.asarray(h)[j]


def _joint(local, raw, t, target):
    """Same location, scale, regularization, clock removal and codebook as learn()."""
    n, m, d = local.shape
    x, norm = scale(raw, t)
    both = np.concatenate([local, np.repeat(x[:, None, :], m, axis=1)], axis=2)
    beta = ridge(both.reshape(n * m, -1), target.ravel(), 1.0)
    err = target - local @ beta[:d] - (x @ beta[d:])[:, None]
    spread = (np.minimum(err * err, 6.0).mean(axis=1) - 1.0) / 2
    spec = dict(
        shared=norm,
        local_beta=beta[:d].tolist(),
        beta=beta[d:].tolist(),
        scale_beta=ridge(x, spread, 0.5).tolist(),
        scale_weight=1.0 / 3,
    )
    table = compress(curves(x, spec), 8)
    spec["table"] = table.tolist()
    return spec


def _empirical(ids, residual, prior=72.0):
    """Same empirical PIT decoder for all fixed-ID and learned-ID broadcasts.

    Each timestamp contributes one sender-panel average rather than 16
    independent observations. An identity map contributes 72 origins of mass.
    """
    thresholds = -ndtri(PROB[1:-1])
    observed = (residual[:, :, None] > thresholds).mean(axis=1)
    updates = np.zeros((8, len(PROB) - 2))
    np.add.at(updates, ids, observed)
    counts = np.bincount(ids, minlength=8)
    table = (updates + prior * PROB[None, 1:-1]) / (counts[:, None] + prior)
    return np.column_stack((np.zeros(8), table, np.ones(8))).tolist()


def fit(h, t, r, assets, reference=None):
    """Fit on senders only. Columns and order in h must correspond to assets."""
    h, t, r = np.asarray(h), np.asarray(t), np.asarray(r)
    if r.shape != h.shape[:2] or len(assets) != h.shape[1] or len(t) != len(h):
        raise ValueError("inconsistent fitting panel")
    if not np.all(np.diff(t) > 0) or not np.isfinite(h).all() or not np.isfinite(r).all():
        raise ValueError("invalid fitting values")
    cfg = learn(h, t, r) if reference is None else reference
    local = normalize(h, t, cfg["individual"])
    target = -lognorm(r) - np.asarray(cfg["time_shift"])[hour(t), None]
    features = _signals(h, assets)
    laws = {key: _joint(local, x, t, target) for key, x in features.items()}
    for delay in (1, 24):
        sel = t >= t[0] + delay * 3600
        old = lagged(features["full"], t, t[sel], delay)
        laws["lag" + str(delay)] = _joint(local[sel], old, t[sel], target[sel])
    # Fixed raw octiles and a 3-hour clock require no predictive encoder.
    residual = target - local @ np.asarray(cfg["local_beta"])
    ref = curves(normalize(features["full"], t, cfg["shared"]), cfg)
    ids = assign(ref, np.asarray(cfg["table"]))
    tables = {"word_emp": _empirical(ids, residual), "clock_emp": _empirical(hour(t) // 3, residual)}
    cutoffs = {}
    for name in ("market_rv1h", "btceth_rv", "breadth1h", "pressure1h"):
        raw = features[name]
        score = raw[:, 2] if name == "btceth_rv" else raw[:, 0]
        cuts = np.quantile(score, np.arange(1, 8) / 8)
        cutoffs[name] = cuts.tolist()
        tables[name + "_emp"] = _empirical(np.searchsorted(cuts, score, side="right"), residual)
    return dict(
        assets=list(map(str, assets)),
        individual=cfg["individual"],
        time_shift=cfg["time_shift"],
        local_beta=cfg["local_beta"],
        laws=laws,
        tables=tables,
        cutoffs=cutoffs,
        last_origin=int(t[-1]),
    )


def encode(spec, hs, t, old=None):
    """Produce competing messages. Each individual arm sends a single 0..7 ID.

    Optional old maps 1 and 24 to sender histories at query minus 1 or 24 hours.
    Omit old to skip the lag controls.
    """
    t = np.asarray(t)
    if t.min() < spec["last_origin"] + 3900:
        raise ValueError("the last fitting outcome must be mature before evaluation")
    signals = _signals(np.asarray(hs), spec["assets"])
    if old is not None:
        for key in (1, 24):
            signals["lag" + str(key)] = common(np.asarray(old[key]))
    ids = {}
    for name, x in signals.items():
        cfg = spec["laws"][name]
        law = curves(normalize(x, t, cfg["shared"]), cfg)
        ids[name] = assign(law, np.asarray(cfg["table"]))
    ids["word_emp"] = ids["full"]
    ids["clock_emp"] = (hour(t) // 3).astype("u1")
    for name, cuts in spec["cutoffs"].items():
        score = signals[name][:, 2 if name == "btceth_rv" else 0]
        ids[name + "_emp"] = np.searchsorted(cuts, score, side="right").astype("u1")
    return ids


def receive(spec, name, message, hc, t, p):
    """A decoder uses only the selected ID stream and local inputs."""
    local = normalize(hc, t, spec["individual"])
    mu = np.asarray(spec["time_shift"])[hour(t), None]
    if name in spec["laws"]:
        cfg = spec["laws"][name]
        table, beta = cfg["table"], cfg["local_beta"]
    else:
        table, beta = spec["tables"][name], spec["local_beta"]
    q = shifted(p, mu + local @ np.asarray(beta))
    return revise(q, np.asarray(table)[message])


def evaluate(spec, hs, hc, t, p, old=None):
    ids = encode(spec, hs, t, old)
    return {k: receive(spec, k, v, hc, t, p) for k, v in ids.items()}
