"""Frozen W semantics scoring. No files, paths, asset sets or data readers are implicit.

Usage: pass an already initialized language.lexicon.Lexicon, the training tape's
labels function and an iterator of (name, stream). One stream in memory at a time.
"""

import numpy as np

ENDPOINTS = ("amplitude12>1.3", "count12>1.75", "body12>0", "flow12>0.3", "jump12>0.5")
FEATURES = ("count", "notional", "size", "imbalance", "displacement", "path", "active", "burst", "jump")
FAMILY = 32
GAP = 0.05
NBOOT = 5000
SIGNS = 2 * ((np.arange(1024)[:, None] >> np.arange(10)) & 1) - 1
I, P, D, W, SHAPE, V1, V6, HIT, VF, AMP, COUNT, RETURN, NET, MAXJUMP = range(14)
Y = slice(14, 19)
NETP = slice(19, 24)
OBS = slice(24, 24 + len(FEATURES))


def _sum(x, n):
    z = np.r_[0.0, x.cumsum(dtype=float)]
    return z[n:] - z[:-n]


def market(lex, labels, d, start, end, gate):
    """Reduce a single calendar month's raw features to the necessary score columns."""
    keep = (d["t"] > start) & (d["t"] <= end)
    t = d["t"][keep]
    if not np.array_equal(t, np.arange(start + 300, end + 1, 300)):
        raise ValueError("expected consecutive complete five-minute intervals")
    ix = np.arange(71, len(t) - 13)
    a = d["a"][keep].astype(float)
    x = d["x"][keep][ix]
    k = d["k"][keep][ix]
    fields = lex.d["fields"].tolist()
    y, targets, _ = labels(a, ix)
    cols = [fields.index(name) for name in ENDPOINTS]
    target_cols = [targets.index(name) for name in ENDPOINTS]
    scores = np.empty((len(ix), len(cols) + 2), np.float32)
    for j in range(0, len(ix), 2048):
        part = slice(j, j + 2048)
        _, _, z, w, shape = lex.encode(x[part], k[part])
        scores[part, :2] = np.column_stack([w, shape])
        scores[part, 2:] = z[:, cols] / lex.d["factor"][cols] + lex.d["center"][cols]
    v, _, r, n, flow, jump, q = a.T
    past = lambda x: _sum(x, 12)[ix - 11]
    v1 = np.sqrt(past(v * v).clip(0) / 12)
    v6 = np.sqrt(_sum(v * v, 72)[ix - 71].clip(0) / 72)
    money = past(q)
    number = past(n)
    # x columns 7 and 11 in the 12-block group contain log length ratio and filled intervals.
    path = np.exp(x[:, 3 * 16 + 7])
    active = x[:, 3 * 16 + 11]
    peak = lambda x: np.lib.stride_tricks.sliding_window_view(x, 12)[ix - 11].max(1)
    features = np.column_stack(
        [
            number / 12,
            money / 12,
            money / np.maximum(number, 1.0e-8),
            past(flow * q) / np.maximum(money, 1.0e-8),
            past(r) / (v1 * np.sqrt(12) + 0.1),
            path,
            active,
            peak(n) / np.maximum(number, 1.0e-8),
            peak(jump) / (v1 * np.sqrt(12) + 0.1),
        ]
    )
    future = ix[:, None] + np.arange(2, 14)
    vol = np.linalg.norm(v[future], axis=1)
    amp = (vol / np.sqrt(12) + 0.1) / (v1 + 0.1)
    activity = (n[future].mean(1) + 0.2) / (number / 12 + 0.2)
    signed = r[future].sum(1) / (vol + 0.1)
    net = (q[future] * flow[future]).sum(1) / (q[future].sum(1) + 0.1)
    maxjump = jump[future].max(1) / (vol + 0.1)
    return np.column_stack(
        [
            d["c"][keep][ix],
            scores[:, :2],
            v1,
            v6,
            vol > gate,
            vol / gate,
            amp,
            activity,
            signed,
            net,
            maxjump,
            y[:, target_cols],
            scores[:, 2:],
            features,
        ]
    ).astype("f")


def collect(streams, lex, labels, start, end, gate):
    """Consume (asset,dict) one at a time; retain only the reduced panel."""
    assets = []
    rows = []
    for name, data in streams:
        rows.append(market(lex, labels, data, start, end, gate))
        assets.append(str(name))
        del data
    return assets, np.arange(start + 21600, end - 3900 + 1, 300), np.vstack(rows)


def _ratio(a, b, tol):
    larger, smaller = np.maximum(a, b).astype(float), np.minimum(a, b).astype(float)
    return np.log((larger + 1.0e-12) / (smaller + 1.0e-12)) / np.log(tol)


def match(t, r, mode="sync"):
    """No words or outcomes enter the matching algorithm."""
    length = len(t)
    idx = np.arange(len(r))
    key = (r[:, I].astype(np.int64) * 16 + r[:, P].astype(np.int64)) * 14 + r[:, D].astype(np.int64)
    if mode == "within":
        period = t // 300 % 288
        weekend = (t // 86400 + 3) % 7 >= 5
        group = (idx // length * 288 + period[idx % length]) * 2 + weekend[idx % length]
    elif mode in ("sync", "tight"):
        group = idx % length
    else:
        raise ValueError(mode)
    key = group * (48 * 16 * 14) + key
    order = np.argsort(key, kind="stable")
    skey = key[order]
    candidates = []
    for lag in range(1, (len(r) // length if mode != "within" else 32)):
        same = np.flatnonzero(skey[lag:] == skey[:-lag])
        if not len(same):
            break
        l, h = order[same], order[same + lag]
        dist = np.zeros(len(l))
        ok = np.ones(len(l), dtype=bool)
        limits = (
            [(V1, 1.05), (V6, 1.10), (OBS.start, 1.25)] if mode == "tight" else [(V1, 1.10), (V6, 1.20)]
        )
        for column, tol in limits:
            d = _ratio(r[l, column], r[h, column], tol)
            ok &= d <= 1
            dist += d * d
        if ok.any():
            candidates.append(np.column_stack([l[ok], h[ok], dist[ok]]))
    if not candidates:
        return np.empty((0, 2), int)
    pairs = np.vstack(candidates)
    rank = np.lexsort((pairs[:, 1], pairs[:, 0], pairs[:, 2]))
    used = np.zeros(len(r), bool)
    matched = []
    for a, b in pairs[rank, :2].astype(int):
        if not (used[a] or used[b]):
            matched.append((a, b))
            used[a] = used[b] = True
    return np.asarray(matched, dtype=int).reshape(-1, 2)


def dictionary(lex):
    columns = [lex.d["fields"].tolist().index(k) for k in ENDPOINTS]
    return lex.d["profile"][:, columns].astype(float)


def calibration(r, tag, features):
    key = r[:, tag].astype(int)
    n = np.bincount(key, minlength=FAMILY)
    return np.column_stack(
        [
            (np.bincount(key, weights=r[:, j], minlength=FAMILY) + 128 * r[:, j].mean()) / (n + 128)
            for j in features
        ]
    )


def freeze(r, pairs):
    """September anchor. The champion descriptor never changes in later months."""
    a, b = pairs.T
    diff = r[a, W] != r[b, W]
    a, b = a[diff], b[diff]
    delta = r[a, OBS].astype(float) - r[b, OBS]
    # Shares and signed quantities are naturally bounded. Use log1p for the three skewed activity levels.
    delta[:, :3] = np.log1p(r[a, OBS][:, :3].astype(float)) - np.log1p(r[b, OBS][:, :3].astype(float))
    scale = np.sqrt((delta**2).mean(0)).clip(1.0e-10)
    descriptors = []
    for word in range(FAMILY):
        x = np.vstack([delta[r[a, W] == word], -delta[r[b, W] == word]])
        effect = x.mean(0) / scale if len(x) else np.zeros(len(scale))
        j = int(np.argmax(abs(effect)))
        descriptors.append(
            dict(feature=FEATURES[j], sign=int(np.sign(effect[j])), n=len(x), effect=float(effect[j]))
        )
    return dict(
        descriptors=descriptors,
        scale=scale.tolist(),
        unsupervised=calibration(r, SHAPE, range(Y.start, Y.stop)).tolist(),
    )


def _dates(t, idx):
    return t[idx % len(t)] // 86400 - t[0] // 86400


def clustered(diff, dates, days):
    """Calendar-block sensitivity. No assumption of independent five-minute observations."""
    d = np.asarray(diff, dtype=float)
    n = np.bincount(dates, minlength=days)
    total = np.bincount(dates, weights=d, minlength=days)
    grouped = np.bincount(np.minimum(np.arange(days) // 3, 9), weights=total, minlength=10)
    support = np.bincount(np.minimum(np.arange(days) // 3, 9), weights=n, minlength=10)
    blocks = int((support > 0).sum())
    out = dict(n=len(d), blocks=blocks, delta=float(d.mean()) if len(d) else None, p=1.0)
    if not len(d):
        return out
    rng = np.random.default_rng(901)
    start = rng.integers(days, size=(NBOOT, (days + 2) // 3))
    ix = (start[:, :, None] + np.arange(3)).reshape(NBOOT, -1)[:, :days] % days
    count = n[ix].sum(1)
    sim = total[ix].sum(1)[count > 0] / count[count > 0]
    leave = n.sum() - n
    delta = (total.sum() - total)[leave > 0] / leave[leave > 0]
    out.update(
        q95=np.percentile(sim, [2.5, 97.5]).tolist(),
        minus_day=[float(delta.min()), float(delta.max())] if len(delta) else None,
    )
    if blocks >= 8:
        threshold = abs(grouped.sum())
        out["p"] = float((np.abs(SIGNS @ grouped) >= threshold - 1.0e-10).mean())
    return out


def _loo(values, pairs, length, n):
    if not len(pairs):
        return None
    used = pairs.ravel() // length
    m = len(pairs) - np.bincount(used, minlength=n)
    d = values.sum() - np.bincount(used, weights=np.repeat(values.astype(float), 2), minlength=n)
    if not np.any(m > 0):
        return None
    q = d[m > 0] / m[m > 0]
    return [float(q.min()), float(q.max())]


def _pred_rank_gain(score, y, hi, lo):
    sign = np.sign(score[hi] - score[lo])
    return float(np.mean(sign * (y[hi] - y[lo])))


def selected(pairs, r, book, j=0):
    a, b = pairs.T
    p = book[r[:, W].astype(int), j]
    keep = abs(p[a] - p[b]) >= GAP
    a, b = a[keep], b[keep]
    rev = p[a] < p[b]
    return np.column_stack([np.where(rev, b, a), np.where(rev, a, b)])


def endpoint(pairs, t, r, book, frozen, j=0, paired_time=True):
    chosen = selected(pairs, r, book, j)
    a, b = chosen.T
    y = r[:, Y.start + j].astype(float)
    diff = y[a] - y[b]
    gap = (
        clustered(diff, _dates(t, a), int((t[-1] - t[0]) // 86400 + 1))
        if paired_time
        else dict(n=len(diff), delta=float(diff.mean()) if len(diff) else None)
    )
    if not len(a):
        return gap
    p = book[r[:, W].astype(int), j]
    gap.update(
        pred_gap=float((p[a] - p[b]).mean()),
        high=float(y[a].mean()),
        low=float(y[b].mean()),
        wins=int((diff > 0).sum()),
        ties=int((diff == 0).sum()),
        losses=int((diff < 0).sum()),
    )
    if j == 0:
        fake = np.asarray(frozen["unsupervised"])[r[:, SHAPE].astype(int), j]
        active = (r[a, P] > 0) & (r[a, I] > 0)
        gap.update(
            active_n=int(active.sum()),
            active_delta=float(diff[active].mean()) if active.any() else None,
            actual_gate_gap=float((r[a, HIT] - r[b, HIT]).mean()),
            shape_rank_gap=_pred_rank_gain(fake, y, a, b),
            continuous_rank_gap=_pred_rank_gain(r[:, NETP.start], y, a, b),
            paired_pred_hi=float(p[a].mean()),
            paired_pred_lo=float(p[b].mean()),
        )
        if paired_time:
            gap["minus_asset"] = _loo(diff, chosen, len(t), len(r) // len(t))
    return gap


def word_table(t, r, pairs, book, frozen):
    a, b = pairs.T
    mask = r[a, W] != r[b, W]
    a, b = a[mask], b[mask]
    first = np.r_[a, b]
    other = np.r_[b, a]
    days = int((t[-1] - t[0]) // 86400 + 1)
    scale = np.asarray(frozen["scale"])
    table = []
    for word, desc in enumerate(frozen["descriptors"]):
        feat = FEATURES.index(desc["feature"])
        tag = r[:, W] == word
        use = tag[first]
        k, l = first[use], other[use]
        x = r[k, OBS.start + feat].astype(float)
        ref = r[l, OBS.start + feat].astype(float)
        delta = np.log1p(x) - np.log1p(ref) if feat < 3 else x - ref
        stats = clustered(delta / scale[feat], _dates(t, k), days)
        stats.update(
            word=word,
            feature=FEATURES[feat],
            expected=desc["sign"],
            count=int(tag.sum()),
            median=float(np.median(x)) if len(x) else None,
            peer_median=float(np.median(ref)) if len(ref) else None,
            forecast=book[word].tolist(),
            observed=r[tag, Y].mean(0, dtype=float).tolist() if tag.any() else None,
            past_medians=np.median(r[tag, OBS], axis=0).tolist() if tag.any() else None,
        )
        table.append(stats)
    return table


def all_pairs(pairs, t, r, book, frozen):
    """Compare rankings on all matched pairs, without selecting on forecast separation."""
    a, b = pairs.T
    y = r[:, Y.start].astype(float)
    d = y[a] - y[b]
    fake = np.asarray(frozen["unsupervised"])[r[:, SHAPE].astype(int), 0]
    p = book[r[:, W].astype(int), 0]
    out = {}
    for name, score in [("word", p), ("shape", fake), ("continuous", r[:, NETP.start])]:
        delta = d * np.sign(score[a] - score[b])
        stats = clustered(delta, _dates(t, a), int((t[-1] - t[0]) // 86400 + 1))
        stats["pred_ties"] = int((score[a] == score[b]).sum())
        stats["wins"] = int((delta > 0).sum())
        stats["losses"] = int((delta < 0).sum())
        out[name] = stats
    return out


def evaluate(assets, t, r, book, frozen, pairs=None):
    """Evaluate a single calendar month after all outcomes have matured."""
    if pairs is None:
        pairs = match(t, r)
    within = match(t, r, "within")
    tight = match(t, r, "tight")
    return dict(
        month=int(t[0]),
        markets=len(assets),
        rows=len(r),
        matched=len(pairs),
        different=int((r[pairs[:, 0], W] != r[pairs[:, 1], W]).sum()),
        all_pairs=all_pairs(pairs, t, r, book, frozen),
        endpoints={name: endpoint(pairs, t, r, book, frozen, j) for j, name in enumerate(ENDPOINTS)},
        within=endpoint(within, t, r, book, frozen, paired_time=False),
        tight=endpoint(tight, t, r, book, frozen),
        words=word_table(t, r, pairs, book, frozen),
    )


def holm(p):
    p = np.asarray(p)
    idx = np.argsort(p)
    out = np.ones(len(p))
    out[idx] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[idx]))
    return out.tolist()


def replication(october, november):
    def repeated(a, b, sign):
        expected = sign or 0
        same = (a["delta"] or 0.0) * expected > 0 and (b["delta"] or 0.0) * expected > 0
        return max(a["p"], b["p"]) if same else 1.0

    out = [repeated(october["endpoints"][key], november["endpoints"][key], 1) for key in ENDPOINTS]
    desc = [repeated(a, b, a["expected"]) for a, b in zip(october["words"], november["words"])]
    return dict(p=out, holm=holm(out), descriptor_p=desc, descriptor_holm=holm(desc))


def score_month(
    streams, lex, labels, start, end, gate, frozen=None, *, origin_start=None, origin_end=None
):
    """Public adapter. Caller's data loader selects an authorized month; no implicit market reads."""
    if frozen is None:
        import json
        from pathlib import Path

        frozen = json.loads((Path(__file__).resolve().parent / "results" / "frozen.json").read_text())
    # Input five-minute end stamps cover (start, end]. Both forecast boundaries are inclusive.
    first = start + 21600 if origin_start is None else int(origin_start)
    last = end - 3900 if origin_end is None else int(origin_end)
    if first % 300 or last % 300 or last < first or first - 21600 < start or last + 3900 > end:
        raise ValueError("aligned origins require a complete preceding 6h and following 65m")
    assets, t, r = collect(streams, lex, labels, first - 21600, last + 3900, gate)
    if not len(t) or t[0] != first or t[-1] != last:
        raise ValueError("requested inclusive origin range was not fully scored")
    result = evaluate(assets, t, r, dictionary(lex), frozen)
    result.update(origin_start=int(t[0]), origin_end=int(t[-1]), clocks=len(t), assets=assets)
    return result
