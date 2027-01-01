"""Paired estimands, with clock-block rather than per-asset sampling."""

import numpy as np
from scipy.optimize import isotonic_regression
from scipy.stats import rankdata

from diagnostic import order, ranking
from panel_data import stats

# Calendar-hour gaps have zero observations but remain part of a block.
BLOCKS = (24, 168, 336)
REPS = 6000
SEED = 22017


def pair(x, z, t, sensitivity=False):
    b = stats.paired(x, z, t, blocks=BLOCKS if sensitivity else (168,), reps=REPS, seed=SEED)
    out = dict(
        n=b["n"],
        arm=b["model"],
        base=b["reference"],
        delta=b["absolute"],
        pct=b["percent"],
        ci=b["blocks"]["168"]["percent"],
        ciAbs=b["blocks"]["168"]["absolute"],
        p=b["blocks"]["168"]["p"],
        wins=b["wins"],
        assets=b["assets"],
        loo=b["loo"],
    )
    if sensitivity:
        month = t.astype("datetime64[s]").astype("datetime64[M]").astype(int)
        months = []
        for m in np.unique(month):
            mask = month == m
            months.append(100 * np.nansum(z[mask] - x[mask]) / np.nansum(z[mask]))
        out.update(
            byMonth=months,
            monthWins=sum(v > 0 for v in months),
            short=b["blocks"]["24"]["percent"],
            long=b["blocks"]["336"]["percent"],
        )
        count = np.isfinite(x).sum(0)
        weight = 1 / count.clip(1)
        out["equalAsset"] = 100 * np.nansum((z - x) * weight) / np.nansum(z * weight)
    return out


def rank_pair(p, q, y, t):
    """All case/control pairs within each hour, then each symbol and week."""
    a, n = ranking(p, y)
    b, m = ranking(q, y)
    assert np.array_equal(n, m)
    ix, length = stats.align(t)
    index = stats.starts(length, 168, REPS, SEED + 168)

    def draw(z):
        return stats.sums(np.bincount(ix, weights=z, minlength=length), index, 168)

    def pack(a, b, n, reps):
        return dict(
            concordance=a.sum() / n.sum(),
            reference=b.sum() / n.sum(),
            pairs=int(n.sum()),
            deltaPP=100 * (a.sum() - b.sum()) / n.sum(),
            ciPP=np.quantile(reps, [0.025, 0.975]),
        )

    concurrent = pack(a, b, n, 100 * draw(a - b) / draw(n))
    weeks = ix // 168
    rows = []
    for j in np.unique(weeks):
        k = weeks == j
        if ((j + 1) * 168) > length + 1:
            continue  # omit the final short segment
        local = y[k]
        pos = np.nansum(local, axis=0)
        neg = np.isfinite(local).sum(0) - pos

        def count(v, k=k, local=local, pos=pos):
            ranks = rankdata(v[k], axis=0, nan_policy="omit")
            return np.nansum(ranks * local) - 0.5 * np.sum(pos * (pos + 1))

        rows.append([count(p), count(q), np.sum(pos * neg)])
    w, r, u = np.transpose(rows)
    rng = np.random.default_rng(SEED + 168)
    idx = rng.integers(0, len(rows), size=(REPS, len(rows)))
    slope = pack(w, r, u, 100 * (w - r)[idx].sum(1) / u[idx].sum(1))
    return dict(hour=concurrent, week=slope)


def split_pair(p, q, y, t):
    """Exact squared-error change from the common miss vs relative errors."""

    def parts(v):
        miss = v - y
        mean = np.nansum(miss, 1, keepdims=True) / np.isfinite(miss).sum(1, keepdims=True).clip(1)
        return np.where(np.isfinite(y), mean**2, np.nan), (miss - mean) ** 2

    a, b = parts(p)
    c, d = parts(q)
    return dict(common=pair(a, c, t), relative=pair(b, d, t))


def revision(p, q, y):
    """Identity BS(q)-BS(p)=2 E[(p-q)(y-q)]-E[(p-q)^2]. No tuning."""
    d = p - q
    cost = np.nanmean(d * d)
    info = np.nanmean(d * (y - q))
    return dict(rms=np.sqrt(cost), cost=cost, alignment=info, exPostSlope=info / cost)


def multiplier(t, reps, block=168):
    """Yield bootstrap repetition counts on each real hour; holes stay holes."""
    ix, n = stats.align(t)
    for sample in stats.starts(n, block, reps, SEED + block):
        end = sample + block
        end[-1] -= len(end) * block - n
        v = np.bincount(sample, minlength=n + block + 1) - np.bincount(
            end, minlength=n + block + 1
        )
        w = np.cumsum(v)
        w[:block] += w[n : n + block]
        yield w[ix]


def potentials(p, y, t, reps):
    """Refit weighted PAV on each resampled set using the same bootstrap plan.

    Group ties once. Keep zero-count values out of the PAV fit. Runs of
    adjacent (all 0 or all 1) groups can safely be pooled before resampling.
    """
    x, z, row, first = order(p, y)
    count = np.diff(np.r_[first, len(x)])
    positive = np.add.reduceat(z, first)
    flag = np.where(positive == 0, 0, np.where(positive == count, 1, 2))
    first = first[np.r_[True, (flag[1:] != flag[:-1]) | (flag[1:] == 2)]]
    loss = np.nansum((p - y) ** 2, axis=1)
    good = np.isfinite(y).sum(1)
    result = []
    for weights in multiplier(t, reps):
        w = weights[row]
        n = np.add.reduceat(w, first)
        a = np.add.reduceat(w * z, first)
        k = n > 0
        mass = n[k].astype("d")
        q = isotonic_regression(a[k] / mass, weights=mass).x
        size = weights @ good
        potential = mass @ (q * (1 - q)) / size
        result.append([potential, weights @ loss / size - potential])
    return np.asarray(result)


def attribution(c, d, a, b):
    """Signs follow lower miscalibration and higher discrimination."""
    diff = d - c
    dsc = a["dsc"] - b["dsc"]
    mcb = b["mcb"] - a["mcb"]
    return dict(
        discrimination=dsc,
        miscalibration=mcb,
        ciD=np.quantile(diff[:, 0], [0.025, 0.975]),
        ciM=np.quantile(diff[:, 1], [0.025, 0.975]),
    )
