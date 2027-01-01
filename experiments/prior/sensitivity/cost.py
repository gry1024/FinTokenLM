"""Accounting addendum for the post-hoc 0.60 check price. No forecast fitting."""
import numpy as np

PRICE = .60


def send(t, asset, probability, minutes):
    issued = np.zeros(len(t), dtype=bool)
    after = {}
    for i in np.flatnonzero(probability >= PRICE):
        a = int(asset[i])
        now = int(t[i])
        if now >= after.get(a, 0):
            issued[i] = True
            after[a] = now + 60*minutes
    return issued


def onsets(t, asset, outcome):
    # Only an ex-post reward. Both preceding hourly windows must be present.
    month = t.astype("datetime64[s]").astype("datetime64[M]")
    first = np.zeros(len(t), dtype=bool)
    for a in np.unique(asset):
        ix = np.flatnonzero(asset == a)
        pre, one, cur = ix[:-2], ix[1:-1], ix[2:]
        known = (t[cur]-t[pre] == 7200) & (month[pre] == month[cur])
        first[cur] = known & outcome[cur] & ~outcome[one] & ~outcome[pre]
    return first


def alerts(group, cal, t, asset, p, yes, masks):
    first = onsets(t, asset, yes)
    ans = []
    for minutes in (0, 65):
        issued = {k: send(t, asset, p[k], minutes) for k in ("T", "T0", "X", "ratio")}
        for sample, keep in masks.items():
            count = cal.resample(cal.total(keep).sum(1))
            for credit, target in (("hour", yes), ("first", first)):
                a = issued["T"] & keep
                for ref in ("T0", "X", "ratio"):
                    b = issued[ref] & keep
                    benefit = (a.astype(int)-b) * (target.astype(float)-PRICE)
                    total = cal.resample(cal.total(benefit).sum(1))
                    interval = np.quantile(total/count, [.025,.975])*keep.sum()
                    ans.append(dict(
                        group=group, population=sample, cooldown=minutes, credit=credit, ref=ref,
                        n=int(keep.sum()), events=int(target[keep].sum()),
                        checks=int(a.sum()), hits=int((a&target).sum()),
                        ref_checks=int(b.sum()), ref_hits=int((b&target).sum()),
                        extra=int(a.sum()-b.sum()), added=int((a & ~b & target).sum()),
                        lost=int((~a & b & target).sum()), gain=int((a & target).sum()-(b & target).sum()),
                        absolute=round(float((a&target).sum()-PRICE*a.sum()), 2),
                        saved=round(float(benefit.sum()), 2), low=round(float(interval[0]), 3),
                        high=round(float(interval[1]), 3)
                    ))
    return ans
