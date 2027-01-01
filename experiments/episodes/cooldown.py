"""Offline accounting for the 65-minute no-repeat rule. No lookahead in dispatch."""
from __future__ import annotations

import argparse
import json
import numpy as np
from run import Panel, LEVEL, HERE, COMPARISONS, GROUPS, alerts, utc, json_value


def dispatch(t, symbol, probability):
    """Only the current origin, symbol, probability and last issued time enter."""
    next_allowed = {}
    issued = np.zeros(len(t), bool)
    for i in np.flatnonzero(probability >= LEVEL):
        s, when = int(symbol[i]), int(t[i])
        if when >= next_allowed.get(s, 0):
            issued[i] = True
            next_allowed[s] = when + 65 * 60
    return issued


def alignment(p):
    m = p.t.astype("datetime64[s]").astype("datetime64[M]")
    a, b, partial, gaps = [], [], [], []
    for asset in np.unique(p.asset):
        ids = np.flatnonzero(p.asset == asset)
        matched = (np.diff(p.t[ids]) == 3600) & (m[ids[1:]] == m[ids[:-1]])
        a.append(ids[:-1][matched])
        b.append(ids[1:][matched])
        name = p.meta["assets"][asset]
        if p.t[ids[-1]] < p.t[-1]:
            partial.append(name)
        if np.any(np.diff(p.clock.row[ids]) != 1):
            gaps.append(name)
    return np.concatenate(a), np.concatenate(b), partial, gaps


def buffer(p, old, current, policy):
    h = p.previous[current].astype(float)
    prev = p.ratio[old].astype(float)
    lower = np.sqrt(np.maximum(0, prev**2 - h**2))
    visits = {
        "prior_event": prev > 1,
        "needs_tail": (prev > 1) & (h <= 1),
        "prior_severe": prev > 2,
        "severe_needs_tail": (prev > 2) & (h <= 1),
        "prior_quiet_severe_first": p.severe[old],
        "quiet_severe_needs_tail": p.severe[old] & (h <= 1),
    }
    out = dict(matched=len(current))
    for k, mask in visits.items():
        ix = current[mask]
        states = {}
        for model in p.p:
            a, b = p.alarm[model], policy[model]
            states[model] = dict(
                prior_calls=a["alarm"][old[mask]].sum(),
                calls=a["alarm"][ix].sum(), hits=a["hit"][ix].sum(),
                cooldown_calls=b["alarm"][ix].sum(), cooldown_hits=b["hit"][ix].sum(),
            )
        out[k] = dict(
            n=len(ix), another=p.y[ix].sum(), arms=states,
            lower_bound_max=lower[mask].max() if len(ix) else None,
            lower_over_one=(lower[mask] > 1).sum(),
        )
    return out


def tally(p, a, unfiltered):
    alarm = a["alarm"]
    blocked = unfiltered["alarm"] & ~alarm
    event = p.phase > 0
    unique, start = a["unique"].sum(), a["first"].sum()
    return dict(
        checks=alarm.sum(), tp=a["hit"].sum(), fp=(alarm & ~event).sum(),
        first=start, late=unique-start, covered=unique,
        repeat=(a["hit"] & ~a["unique"] & (p.phase != 3)).sum(),
        left_hits=(a["hit"] & (p.phase == 3)).sum(), blocked=blocked.sum(),
        blocked_first=(blocked & (p.phase == 1)).sum(),
        blocked_fp=(blocked & ~event).sum(), severe=a["hit"][p.severe].sum(),
        first_quiet=a["hit"][p.first_quiet].sum(),
    )


def compare(p, a, b):
    delta = a["alarm"].astype(int) - b["alarm"]
    new, old = delta > 0, delta < 0
    out = dict(
        extra=delta.sum(), added=(new & p.y).sum(), lost=(old & p.y).sum(),
        fp_added=(new & ~p.y).sum(), fp_removed=(old & ~p.y).sum(),
    )
    for key in ("hit", "unique", "first"):
        d = a[key].astype(int) - b[key]
        value = 5 * d - delta
        # A run may be discovered at different hours by the two policies.
        # Credit it at the actual first alert for the block estimate. For the
        # added/lost counts, match episode identities, not those alert hours.
        left = set(p.eid[a[key]]) if key == "unique" else set(np.flatnonzero(a[key]))
        right = set(p.eid[b[key]]) if key == "unique" else set(np.flatnonzero(b[key]))
        stats = p.stat(value)
        out[key] = dict(
            gain=d.sum(), added=len(left-right), lost=len(right-left), saved=value.sum(),
            ci=stats["ci"] * len(value),
        )
    return out


def cases(p, result):
    first = p.phase == 1
    w, mix, x = [result[k]["alarm"] for k in ("T", "mix", "X")]
    masks = dict(
        T_blocked=first & p.alarm["T"]["alarm"] & ~w,
        mix_only=first & mix & ~x, X_only=first & x & ~mix,
    )
    scale = np.asarray(p.meta["assets"])[p.asset]
    data = {}
    for label, mask in masks.items():
        ix = np.flatnonzero(mask)
        if not len(ix):
            data[label] = None
            continue
        i = ix[np.lexsort((scale[ix], p.t[ix]))[0]]
        rows = np.flatnonzero((scale == scale[i]) & (np.abs(p.t - p.t[i]) <= 7200))
        path = []
        for j in rows:
            path.append(dict(
                utc=utc(p.t[j]), previous=p.previous[j], y=p.ratio[j], phase=p.phase[j],
                probabilities={k: v[j] for k, v in p.p.items()},
                issued=[k for k,v in result.items() if v["alarm"][j]],
            ))
        data[label] = dict(symbol=scale[i], utc=utc(p.t[i]), path=path)
    return data


def replay(group):
    p = Panel(group)
    scheduled = {k: dispatch(p.t, p.asset, v) for k, v in p.p.items()}
    # Everything below is outcome-based accounting. It never changes dispatch.
    served = {k: alerts(v, p.phase, p.eid) for k, v in scheduled.items()}
    earlier, now, partial, gaps = alignment(p)
    report = dict(
        group=group, n=len(p.y), short_files=partial, resumed_after_gap=gaps,
        buffer=buffer(p, earlier, now, served),
        models={k: tally(p, a, p.alarm[k]) for k,a in served.items()},
        pairs={a+"-"+b: compare(p, served[a], served[b]) for a,b in COMPARISONS},
        cases=cases(p, served),
    )
    (HERE / f"{group}-cooldown.json").write_text(
        json.dumps(report, default=json_value, ensure_ascii=False, allow_nan=False, indent=1)+"\n",
        encoding="utf-8",
    )
    for k,v in report["pairs"].items():
        print(group, k, "checks", int(v["extra"]), "units by hour, episode, onset",
              *[int(v[key]["saved"]) for key in ("hit", "unique", "first")])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("groups", nargs="*")
    for name in cli.parse_args().groups or GROUPS:
        if name not in GROUPS + ("prior",):
            cli.error("unknown study")
        replay(name)
