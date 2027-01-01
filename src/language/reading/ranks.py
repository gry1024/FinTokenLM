"""Update at a UTC midnight from completed forecasts only. No model dependency."""
import numpy as np

DAY = 86400
BINS = 100
PRIOR = 168
WINDOW = 28
LEVELS = np.array([.05, .95, .90])


def percentile(samples, actual):
    """Midrank of the realization. Samples [origins, paths] are in gate units."""
    x = np.asarray(samples)
    y = np.asarray(actual)[:, None]
    left, right = (x < y).sum(1), (x <= y).sum(1)
    return (.5 * (left + right) + .5) / (x.shape[1] + 1)


def bins(pit):
    return np.minimum(np.asarray(pit)*BINS, BINS-1).astype("u1")


def today(day, t, asset, active, ranks, size):
    """One maturity-safe table [market, status, original CDF grid point]."""
    assert day % DAY == 0
    i = np.searchsorted(t, day-WINDOW*DAY)
    j = np.searchsorted(t, day-3900, side="right")
    u = (asset[i:j].astype(int)*2 + active[i:j])*BINS + ranks[i:j]
    count = np.bincount(u, minlength=size*2*BINS).reshape(size, 2, BINS)
    pooled = count.sum(0) + PRIOR/BINS
    weight = count + PRIOR*pooled/pooled.sum(-1,keepdims=True)
    total = np.cumsum(weight, axis=-1)
    cdf = np.zeros((*total.shape[:-1], BINS+1))
    cdf[...,1:] = total/total[...,-1:]
    return cdf


def read(cdf, p):
    """Read P(Y>1) and the original ranks corresponding to the desired limits."""
    j = np.arange(len(cdf))
    z = BINS*(1.-np.asarray(p, dtype="d"))
    l = np.minimum(z.astype(int), BINS-1)
    adjusted = 1-(cdf[j,l] + (z-l)*(cdf[j,l+1]-cdf[j,l]))
    ranks = []
    for level in LEVELS:
        l = (cdf < level).sum(1)-1
        ranks.append((l + (level-cdf[j,l])/(cdf[j,l+1]-cdf[j,l]))/BINS)
    return adjusted, np.column_stack(ranks)


def walk(t, asset, active, ranks, p, start, stop=None):
    """Historical replay on [start, stop), arrays in time order including warm-up."""
    end = len(t) if stop is None else stop
    size = int(asset.max()) + 1
    prob = np.empty(end-start)
    grades = np.empty((end-start,len(LEVELS)))
    dates = (t[start:end]//DAY)*DAY
    for day in np.unique(dates):
        table = today(day,t,asset,active,ranks,size)
        i,j = np.searchsorted(dates,[day,day+DAY])
        ix = slice(start+i,start+j)
        prob[i:j], grades[i:j] = read(table[asset[ix],active[ix].astype(int)],p[ix])
    return prob, grades


def intervals(samples, grades, ordered=False):
    """Per-row interpolated quantiles in the same convention as torch.quantile."""
    x = samples if ordered else np.sort(samples, axis=1)
    z = (x.shape[1]-1)*np.asarray(grades)
    i = np.arange(len(x))[:,None]
    l = np.minimum(z.astype(int), x.shape[1]-2)
    return x[i,l].astype("d") + (z-l)*(x[i,l+1].astype("d")-x[i,l])

