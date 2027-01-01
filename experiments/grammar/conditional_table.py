"""5-bit conditional table for the buffered hourly volatility alarm.

Uses field's existing context.levels and language.tape routines. The module
has no data paths. Fit once per fold on *source* calibration months only.
Pass raw (b, t, u) triples in a fixed asset order. hi is the final admissible
label timestamp, in UTC seconds. Outputs are shaped (asset, origin).

    training = panel(source_streams, lo0, hi0, 300, lex, controls)
    model = fit(training)
    test = panel(target_streams, lo1, hi1, 3600, lex, controls)
    result = predict(test, model)
    brier = ((result['p']['r+h+w'] - result['y'])**2).mean()

Only issue() needs field dependencies. y is already the binary alarm.
The centered table is a diagnostic that preserves each R,H cell's mean on
the calibration set. It has no effect on the ordinary three-level estimator.
"""
import numpy as np

PRIOR = 128
Q = {'speed': 8, 'short': 4, 'heat': 8, 'pace': 8, 'activity': 32}


def issue(raw, lo, hi, step, lex, controls):
    from language.tape import prepare, rolling
    from context import levels

    b, t, u = raw
    ii = np.flatnonzero((t >= lo) & (t + 3900 <= hi) & (t % step == 0))
    if not len(ii) or ii[0] < 71 or ii[-1] + 13 >= len(t):
        raise ValueError('Need six hours of history and 65 minutes for all labels')
    first = max(0, ii[0] - 79)
    sl = slice(first, ii[-1]+14)
    if not np.all(np.diff(t[sl]) == 300):
        raise ValueError('Non-contiguous five-minute series')
    x, k, a, _ = prepare(b[sl], t[sl], u)
    i = ii - first
    x = x[i]
    w, shape = lex.encode(x, k[i])[-2:]
    f = lambda key: levels.infer(controls[key], x)[0]
    d = dict(t=t[ii], y=(levels.hourly_y(a, i) > 1).astype('u1'),
             r=f('past'), w=w, shape=shape, vol=f('vol'), ratio=f('ratio'))
    if 'risk' in controls:
        d['risk'] = f('risk')
    v, _, r, n, _, j, _ = a.astype(float).T
    h = i[:, None] + np.arange(-11, 1)
    z = np.linalg.norm(v[h], axis=1)
    z6 = np.sqrt(np.maximum(rolling(v*v, 72)[i], 0.0) / 6)
    div = lambda a, b: np.divide(a, b, out=np.zeros_like(a), where=b > 1.e-8)
    heat = ((np.linalg.norm(v[h[:, -3:]], axis=1)/np.sqrt(3)+.1)
            / (np.linalg.norm(v[h[:, :9]], axis=1)/3+.1))
    pace = (n[h[:, -3:]].mean(1)+.1)/(n[h[:, :9]].mean(1)+.1)
    # Raw feature 11 is b[:,14]/20 averaged over the last 12 blocks.
    # It counts 15-second cells containing trades, even at unchanged prices.
    d.update(speed=((z+.1)/(z6+.1)).astype('f'),
             short=div(v[i]**2, z*z).astype('f'), heat=heat.astype('f'),
             pace=pace.astype('f'), activity=x[:, 48+11])
    body = div(r[h].sum(1), z).astype('f')
    jump = (div(j[h].max(1), z)**2).astype('f')
    bits = [d['activity'] < .25, abs(body) >= 1, jump >= .25,
            d['pace'] >= 1.3, d['heat'] >= 1.3]
    d['manual'] = sum(flag.astype('u1') << j for j, flag in enumerate(bits))
    return d


def panel(streams, lo, hi, step, lex, controls):
    """A generator of raw triples avoids retaining each full market series."""
    rows = [issue(raw, lo, hi, step, lex, controls) for raw in streams]
    if any(not np.array_equal(a['t'], rows[0]['t']) for a in rows):
        raise ValueError('Origins differ between assets')
    return {k: np.stack([a[k] for a in rows]) for k in rows[0]}


def _codes(data, cuts, seed):
    bins = {k: np.searchsorted(c, data[k], side='left').astype('u1')
            for k, c in cuts.items()}
    labels = {k: data[k] for k in ('r','w','shape','vol','ratio','risk','manual') if k in data}
    labels.update(h=4*bins['speed']+bins['short'],
                  h1=4*bins['heat']+bins['short'],
                  h2=4*bins['pace']+bins['short'],
                  active=bins['activity'])
    # Truly random, independent 5-bit placebo. Never shuffle the target tape.
    labels['shuffle'] = np.random.default_rng(seed).integers(0, 32, size=data['r'].shape, dtype='u1')
    return labels


def _key(labels, name):
    idx = np.zeros(labels['r'].shape, dtype=np.int32)
    for tag in name.split('+'):
        idx = 32*idx + labels[tag]
    return idx


def _centered(p, n, a):
    # Remove the calibration error of the parent R,H cell before smoothing.
    # Recenter on its original prediction, enforcing valid probabilities.
    p = p[:, None]
    a = a.reshape(-1, 32)
    n = n.reshape(-1, 32)
    total = n.sum(1, keepdims=True)
    mean = a.sum(1, keepdims=True) / total.clip(min=1)
    delta = (a-n*mean)/(n+PRIOR)
    lo = np.full_like(p, -1.)
    hi = np.full_like(p, 1.)
    for _ in range(42):
        shift = (lo+hi)/2
        pooled = (np.clip(p+delta+shift, 0., 1.)*n).sum(1, keepdims=True)
        lo = np.where(pooled < p*total, shift, lo)
        hi = np.where(pooled < p*total, hi, shift)
    return np.where(n > 0, np.clip(p+delta+(lo+hi)/2, 0., 1.), p).ravel()


def fit(data, seed=61023):
    """All empirical quantiles and conditional frequencies are fit here."""
    cuts = {k:np.quantile(data[k], np.arange(1, n)/n) for k,n in Q.items()}
    codes = _codes(data, cuts, seed)
    names = ['r'] + ['r+'+k for k in codes if k!='r']
    names += ['r+h+'+k for k in codes if k not in ('r','h')]
    names += ['r+w+h']
    y = data['y'].ravel()
    p, n, hits = {}, {}, {}
    for key in names:
        idx = _key(codes, key).ravel()
        n_cells = 32**len(key.split('+'))
        n[key] = np.bincount(idx, minlength=n_cells)
        hits[key] = np.bincount(idx, weights=y, minlength=n_cells)
        if key == 'r':
            p[key] = np.where(n[key] > 0, hits[key]/n[key].clip(min=1), y.mean())
        else:
            parent = p[key.rsplit('+',1)[0]]
            p[key] = (hits[key]+PRIOR*np.repeat(parent,32))/(n[key]+PRIOR)
    centered = _centered(p['r+h'], n['r+h+w'], hits['r+h+w'])
    return dict(p=p, n=n, hits=hits, centered=centered, cuts=cuts,
                rows=int(y.size), last=int(data['t'].max())+3900)


def predict(data, model, seed=70023):
    """Return probabilities, unsmoothed counts and the 5-bit component IDs."""
    if data['t'].min() < model['last']:
        raise ValueError('A calibration label had not matured before evaluation')
    codes = _codes(data, model['cuts'], seed)
    p, n = {}, {}
    for key, table in model['p'].items():
        idx = _key(codes, key)
        p[key] = table[idx]
        n[key] = model['n'][key][idx]
    p['r+h+w.centered'] = model['centered'][_key(codes, 'r+h+w')]
    n['r+h+w.centered'] = n['r+h+w']
    return dict(t=data['t'][0] if data['t'].ndim == 2 else data['t'],
                p=p, n=n, codes=codes, y=data['y'])


def evaluate(streams, lo, hi, lex, controls, model, step=3600, seed=70023):
    return predict(panel(streams, lo, hi, step, lex, controls), model, seed)
