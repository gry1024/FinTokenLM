"""Marginal value after supplying public information to both parties for free.

A fixed local + free model is fitted first, then its sender-side residuals are
used to fit three-bit channels. Within a tier no receiver parameter is refitted
when a channel is added or removed.
"""

from __future__ import annotations
import numpy as np
from engine.common_word import curves, assign, revise, shifted
from engine.relay import hour, normalize, lognorm, common
from exp.common_fit import compress, learn
from exp.relay_fit import ridge, scale

try:
    from .public_controls import _joint
except ImportError:
    from public_controls import _joint


def inputs(h, assets):
    main = np.isin(assets, ["BTC", "ETH"])
    if main.sum() != 2:
        raise ValueError("both BTC and ETH are required for this control")
    leaders = common(h[:, main])
    peers = common(h[:, ~main])
    rv = common(h)[:, 2::3]
    breadth = (h[:, :, ::3] > 0).mean(axis=1)
    direction = peers[:, np.arange(15) % 3 != 2]
    simple = np.column_stack([peers[:, j::3].mean(axis=1) for j in (0, 1, 2)])
    stack = h[:, main].reshape(len(h), -1)
    public = {
        "stack": stack,
        "public15": np.column_stack([leaders[:, 1::3], breadth, rv]),
        "public40": np.column_stack([stack, breadth, rv]),
        "majors": leaders,
        "majors_rv": np.column_stack([leaders, rv]),
        "majors_rv_breadth": np.column_stack([leaders, rv, breadth]),
    }
    channels = {"all": common(h), "rest": peers, "direction": direction, "simple": simple}
    return public, channels


def fit(h, t, r, assets, reference=None, tier="majors"):
    cfg = learn(h, t, r) if reference is None else reference
    local = normalize(h, t, cfg["individual"])
    errors = -lognorm(r) - np.asarray(cfg["time_shift"])[hour(t), None]
    fields, channels = inputs(h, assets)
    free = _joint(local, fields[tier], t, errors)
    x = normalize(fields[tier], t, free["shared"])
    # A local PIT score e becomes (1-s)e-mu after the free location/scale update.
    mu = x @ free["beta"]
    s = x @ free["scale_beta"] * free["scale_weight"]
    residual = (errors - local @ free["local_beta"]) * (1.0 - s[:, None]) - mu[:, None]
    laws = {}
    for name, raw in channels.items():
        z, norm = scale(raw, t)
        projection = ridge(x, z, 0.05)
        for partial in (False, True):
            # The partial arm removes linearly predictable public information.
            cov = z - x @ projection if partial else z
            beta = ridge(cov, residual.mean(axis=1), 1.0)
            error = residual - (cov @ beta)[:, None]
            spread = (np.minimum(error**2, 6.0).mean(axis=1) - 1.0) / 2
            spec = dict(
                shared=norm,
                beta=beta.tolist(),
                scale_weight=1 / 3,
                scale_beta=ridge(cov, spread, 0.5).tolist(),
                projection=projection.tolist() if partial else None,
            )
            spec["table"] = compress(curves(cov, spec), 8).tolist()
            laws[name + ("_partial" if partial else "")] = spec
    return dict(
        assets=list(map(str, assets)),
        tier=tier,
        individual=cfg["individual"],
        time_shift=cfg["time_shift"],
        free=free,
        laws=laws,
        end=int(t[-1]),
    )


def encode(spec, hs, t):
    if np.min(t) < spec["end"] + 3900:
        raise ValueError("evaluation starts before fitting labels mature")
    fields, channels = inputs(hs, spec["assets"])
    public = fields[spec["tier"]]
    x = normalize(public, t, spec["free"]["shared"])
    result = {}
    for name, cfg in spec["laws"].items():
        z = normalize(channels[name.removesuffix("_partial")], t, cfg["shared"])
        if cfg["projection"] is not None:
            z -= x @ cfg["projection"]
        result[name] = assign(curves(z, cfg), np.asarray(cfg["table"]))
    return public, result


def base(spec, public, hc, t, p):
    cfg = spec["free"]
    state = normalize(hc, t, spec["individual"])
    offset = np.asarray(spec["time_shift"])[hour(t), None] + state @ cfg["local_beta"]
    x = normalize(public, t, cfg["shared"])
    return revise(shifted(p, offset), curves(x, cfg))


def evaluate(spec, hs, hc, t, p):
    public, messages = encode(spec, hs, t)
    q = base(spec, public, hc, t, p)
    return dict(
        free=q,
        **{
            name: revise(q, np.asarray(spec["laws"][name]["table"])[ids])
            for name, ids in messages.items()
        },
    )
