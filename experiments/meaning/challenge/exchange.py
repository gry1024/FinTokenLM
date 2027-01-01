"""A deterministic, disjoint within-market swap. Outcome labels never select partners."""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
from score import HERE, rows, masks, reader, FIELDS, GROUPS, DATA, READERS, losses, Calendar, write_csv


def match(z, packet, handmade):
    # Do not use W or any predicted or observed outcome to form groups.
    stamp = z["t"].astype("i8")
    month = stamp.astype("datetime64[s]").astype("datetime64[M]").astype("i8")
    key = month * 256 + z["asset"]
    for column, size in zip((*packet[:, :3].T, handmade["C"], handmade["H"]), (48, 16, 14, 32, 32)):
        key = key * size + column
    order = np.argsort(key, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(key[order]))+1, len(key)]
    left, right = [], []
    possible = np.zeros(len(key), bool)
    for lo, hi in zip(starts[:-1], starts[1:]):
        if hi - lo < 2:
            continue
        members = order[lo:hi]
        t = stamp[members]
        possible[members] = ((t - t[0]) >= 86400) | ((t[-1] - t) >= 86400)
        j = len(t) // 2
        for i in range(j):
            while j < len(t) and t[j] < t[i] + 86400:
                j += 1
            if j >= len(t):
                break
            left.append(members[i])
            right.append(members[j])
            j += 1
    return np.asarray(left), np.asarray(right), possible


def estimates(meta, z, packet, index):
    periods = z["t"][index].astype("datetime64[s]").astype("datetime64[M]")
    p = np.empty((len(index), 66))
    for m in meta["months"]:
        pick = periods == np.datetime64(m)
        with np.load(DATA / (m + ".npz")) as f:
            p[pick] = reader(f, packet[index[pick]], READERS["word"])
            names = f["labels"]
    return p, names


def examples(meta, z, packet, codes, answer, l, r, pa, pb, pick, tasks):
    valid = np.flatnonzero(pick)
    if len(valid) == 0:
        return None
    symbols = np.array(meta["assets"])[z["asset"]]
    i = valid[np.lexsort((symbols[l[valid]], z["t"][l[valid]]))[0]]
    pair = []
    for ix, p in [(l[i], pa[i]), (r[i], pb[i])]:
        pair.append(dict(
            utc=str(np.datetime64(int(z["t"][ix]), "s"))[0:16]+"Z",
            market=symbols[ix], W=int(packet[ix,3]), IPD=packet[ix,:3].tolist(),
            C=int(codes["C"][ix]), H=int(codes["H"][ix]), activity=int(codes["active"][ix]),
            targets={name:dict(prob=float(q), reality=int(y)) for name,q,y in zip(tasks,p,answer[ix])},
        ))
    return pair


def summarize(group):
    meta, z, packet, answer, codes = rows(group)
    left, right, eligible = match(z, packet, codes)
    p, names = estimates(meta, z, packet, np.r_[left, right])
    a, b = np.split(p, 2)
    changed = packet[left, 3] != packet[right, 3]
    dense = masks(codes)["dense"]
    active = dense[left] & dense[right]
    account = (
        (losses(a, answer[left]) + losses(b, answer[right]))/2,
        (losses(b, answer[left]) + losses(a, answer[right]))/2,
    )
    clock = Calendar(meta, z, 168)
    old, swap = [x.mean(1) for x in account]
    results = []
    population = dict(n=len(dense), markets=len(np.unique(z["asset"])), eligible=int(eligible.sum()))
    for subset, pick in (("matched", np.ones(len(left), bool)), ("dense", active)):
        n = int(pick.sum())
        diff = changed & pick
        info = dict(
            pairs=n, markets=len(np.unique(z["asset"][left[pick]])),
            changed=int(diff.sum()), changed_markets=len(np.unique(z["asset"][left[diff]])),
            rows=2*n, percent_all=200*n/len(dense), percent_changed=100*int(diff.sum())/n,
            percent_pool=200*n/(dense.sum() if subset=="dense" else len(dense)),
        )
        population[subset] = info
        for metric, (low, stop) in FIELDS.items():
            actual = old[pick, low:stop].mean(1)
            replacement = swap[pick, low:stop].mean(1)
            score = dict(
                group=group, sample=subset, task=metric, observed=actual.mean(),
                swapped=replacement.mean(), delta=(replacement-actual).mean(),
                pct=100*(replacement-actual).sum()/replacement.sum(),
                contribution=(replacement-actual).sum()*2/len(dense),
            )
            for when, ix in (("earlier",left),("later",right)):
                t = clock.row[ix[pick]]
                def draw(x):
                    return clock.resample(np.bincount(t, x, minlength=meta["hours"]))
                baseline = draw(replacement)
                diff_sum = draw(replacement-actual)
                ok = baseline > 1.e-12
                l,h = np.quantile(100*diff_sum[ok]/baseline[ok], [.025, .975])
                score[when+"_low"] = l
                score[when+"_high"] = h
            results.append(score)
    case = examples(meta, z, packet, codes, answer, left, right, a, b, active & changed, names)
    return population, results, case


def main():
    summary, details, cases = {}, [], {}
    for group in GROUPS:
        summary[group], rr, cases[group] = summarize(group)
        print(group, summary[group], flush=True)
        details.extend(rr)
    write_csv("exchange.csv", details)
    for k, val in (("coverage",summary), ("examples",cases)):
        (HERE / (k+".json")).write_text(json.dumps(val, indent=1, allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
