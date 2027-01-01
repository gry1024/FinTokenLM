"""Replay receiver-side calibration using only packaged rows. NumPy only."""
from pathlib import Path
import argparse
import csv
import os
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
LQ = HERE.parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
import numpy as np
from meaning.latequery.reuse.score import FIELDS, inputs
from meaning.latequery.questions import events, issue, reader
from meaning.revision.read import tables
from proof.read import Calendar, holm, test

GROUPS = ("late", "first")
DAY, LAG, PENALTY = 86_400, 3_900, 128
NAMES = ("RV", "N", "new")
MAIN = (("RV", "XW", "XQv"), ("new", "XW", "XQv"), ("new", "XW", "X"),
        ("new", "XQvW", "XQv"), ("new", "XQvW", "XQvQn"))


def data(group):
    """Order is old RV and N questions, followed by the six additional questions."""
    names, t, ix, codes, old = inputs(group)
    with np.load(ROOT / "experiments/prior/stack/fresh" / (group + ".npz")) as f:
        assert names == f["assets"].tolist()
        for a, b in ((t, "t"), (ix, "asset"), (codes["W"], "id_last")):
            np.testing.assert_array_equal(a, f[b])
        x = f["p__raw"].astype(float)
        previous = f["previous"]
        realized = f["y"]  # Only the historical illustration uses the gate outcome.
    with np.load(LQ / (group + ".npz")) as f:
        np.testing.assert_array_equal(f["t"], t)
        np.testing.assert_array_equal(f["asset"], ix)
        s = f["stats"].astype(float)
        s[f["edits"]] = f["exact"]
        y = np.column_stack([old, events(s)]).astype(float)
        periods, n, yes = f["periods"], f["n"], f["yes"]
    with np.load(LQ / ("direct_" + group + ".npz")) as f:
        np.testing.assert_array_equal(periods, f["periods"])
        q, dn, dy = f["codes"], f["n"], f["yes"]
    with np.load(LQ / "reuse" / (group + ".npz")) as f:
        np.testing.assert_array_equal(periods, f["periods"])
        np.testing.assert_array_equal(dn, f["direct_n"])
        cal, vn, vy = f["cal"], f["v_count"], f["v_yes"]
    month = t.astype("datetime64[s]").astype("datetime64[M]")
    assert np.unique(month).astype("U").tolist() == periods.tolist()
    base = np.empty_like(y)
    packets = {k: np.full_like(y, np.nan) for k in (*codes, "Qv", "Qn")}
    for i, m in enumerate(periods):
        use = month == np.datetime64(m)
        before, after = tables(m), issue(n[i], yes[i])
        after["V"] = reader(vn[i], vy[i])
        base[use, :2] = before["mean"][FIELDS]
        base[use, 2:] = np.rint(10000 * yes[i, 0].sum(0) / n[i, 0].sum()) / 10000
        for k, ids in codes.items():
            packets[k][use, :2] = before[k][ids[use]][:, FIELDS]
            packets[k][use, 2:] = after[k][ids[use]] / 10000
        for j, k in enumerate(("Qv", "Qn")):
            ids = q[use, j]
            packets[k][use, j] = reader(dn[i, j], cal[i, j, :, None])[ids, 0] / 10000
            packets[k][use, 2:] = reader(dn[i, j], dy[i, j])[ids] / 10000
    clock = Calendar(dict(assets=names, hours=len(np.unique(t))),
                     dict(t=t, asset=ix, previous=previous), 168)
    i = np.flatnonzero((t >= t[0] + 56 * DAY) & (x >= .2))[0]
    midnight = t[i] // DAY * DAY
    prior = (x >= .2) & (t >= midnight - 56*DAY) & (t+LAG <= midnight)
    sample = dict(group=group, market=names[ix[i]], utc=str(t[i].astype("datetime64[s]")),
                  x=x[i], previous=previous[i], realized=realized[i],
                  settled=int(prior.sum()), last=str((t[prior].max()+LAG).astype("datetime64[s]")),
                  W=codes["W"][i], C=codes["C"][i], Qv=q[i, 0], Qn=q[i, 1])
    return t, x, y, base, packets, clock, (i, sample)


class Days:
    """Per-alarm-stratum daily cutoffs. No same-day settlements are consumed."""
    def __init__(self, stamp):
        assert np.all(np.diff(stamp) >= 0)
        days, self.day = np.unique(stamp // DAY * DAY, return_inverse=True)
        lo = np.searchsorted(stamp, days - 56 * DAY)
        hi = np.searchsorted(stamp, days - LAG, side="right")
        self.cuts = np.unique(np.r_[lo, hi])
        self.lo, self.hi = np.searchsorted(self.cuts, [lo, hi])

    def grams(self, a):
        # Sum sufficient statistics only over eligible historical rows [lo, hi).
        prefix = np.zeros((len(self.cuts), a.shape[1], a.shape[1]))
        for i, (l, r) in enumerate(zip(self.cuts, self.cuts[1:])):
            prefix[i+1] = prefix[i] + a[l:r].T @ a[l:r]
        return prefix[self.hi] - prefix[self.lo]


def read(t, x, y, m, packets):
    """All forecasts for one question. The response is only used via past Gram matrices."""
    names = list(packets)
    choices = [(k,) for k in names]
    if "Qv" in names and "Qn" in names:
        choices += [("Qv", k) for k in ("W", "Qn", "C", "S")]
    logit = np.log(x.clip(1e-10, 1) / (1-x).clip(1e-10, 1)).clip(-8, 8)
    z = (logit - np.log(.2/.8)) / 4
    feature = np.column_stack([np.ones(len(t)), z, z*z, *[10*(p-m) for p in packets.values()]])
    out = {"raw"+k: v for k, v in packets.items()}
    for use in (x < .2, x >= .2):
        days = Days(t[use])
        design = feature[use]
        gram = days.grams(np.column_stack([design, (y-m)[use]]))
        for selected in [(), *choices]:
            for rich in ((False, True) if len(selected) == 1 else (True,)):
                name = ("X" if rich else "flag") + "".join(selected)
                cols = ([0, 1, 2] if rich else [0]) + [3+names.index(a) for a in selected]
                target = np.zeros(len(cols))
                if selected:
                    target[-len(selected):] = .1 / len(selected)
                g = gram[:, cols, :][:, :, cols] + PENALTY * np.eye(len(cols))
                rhs = gram[:, cols, -1] + PENALTY * target
                beta = np.linalg.solve(g, rhs[:, :, None])[:, :, 0]
                v = np.einsum("ij,ij->i", design[:, cols], beta[days.day])
                if name not in out:
                    out[name] = np.empty(len(t))
                out[name][use] = (m[use] + v).clip(0, 1)
    return out


def losses(t, x, y, base, packets, example, result):
    err = {}
    index, sample = example
    alarm = x >= .2
    topics = ("amplitude", "activity", "reversal")
    for j in range(y.shape[1]):
        valid = {k: a[:, j] for k, a in packets.items() if not np.isnan(a[0, j])}
        p = read(t, x, y[:, j], base[:, j], valid)
        result["examples"].append(dict(**sample, item=j, actual=int(y[index, j]),
             **{k: p[k][index] if k in p else "" for k in ("X", "XW", "XQv", "XQn", "XC")}))
        if j >= 2:
            if j % 2 == 0:
                left = {k: v[alarm] - y[alarm, j] for k, v in p.items() if k.startswith("X")}
            else:
                for k, a in left.items():
                    b = p[k][alarm] - y[alarm, j]
                    result["topics"].append(dict(group=sample["group"], task=topics[j//2 - 1],
                         reader=k, brier=((a*a+b*b)/2).mean(),
                         either=((a+b)**2/4).mean(), side=((a-b)**2/4).mean()))
        key = NAMES[min(j, 2)]
        for k, v in p.items():
            e = err.setdefault(k, {})
            e[key] = e.get(key, 0.) + (v-y[:, j])**2 / (6 if j >= 2 else 1)
    return err


def report(group, result):
    t, x, y, base, packets, clock, example = data(group)
    loss = losses(t, x, y, base, packets, example, result)
    for flag, use in (("all", np.ones(len(t), bool)), ("alarm", x >= .2),
                      ("quiet", x < .2), ("previous", clock.high)):
        info = dict(group=group, sample=flag, n=int(use.sum()), hours=len(np.unique(t[use])))
        def draw(a):
            return clock.resample(np.bincount(clock.row, weights=a, minlength=len(clock.hours)))

        count = draw(use)
        def compare(candidate, reference, task, r=0.):
            def difference(question):
                return loss[reference][question] - loss[candidate][question]
            values = (1-r)*difference(task) + r*difference("new")
            diff = values[use].mean()
            interval, p = test(draw(values*use)/count, diff)
            return dict(**info, task=task, candidate=candidate, reference=reference,
                        delta=diff, lo=interval[0], hi=interval[1], p=p)

        for k, err in loss.items():
            if flag != "previous" or k.startswith("raw"):
                result["scores"].append(dict(**info, reader=k,
                    **{task: err[task][use].mean() if task in err else "" for task in NAMES}))
        if flag == "alarm":
            for task, a, b in MAIN:
                result["main"].append(compare(a, b, task))
            for k in ("C", "S", "H", "V"):
                for task in NAMES:
                    result["other"].append(compare("XW", "X"+k, task))
            for k in ("C", "S"):
                result["extra"].append(compare("XQvW", "XQv"+k, "new"))
        if flag not in ("alarm", "previous"):
            continue
        for layer in (("raw",) if flag == "previous" else ("raw", "flag", "X")):
            for task, code in (("RV", "Qv"), ("N", "Qn")):
                for r in (0., .25, .5, .75, 1.):
                    row = compare(layer+"W", layer+code, task, r)
                    result["mix"].append(dict(**row, r=r))


def run(save=False):
    result = dict(main=[], scores=[], mix=[], other=[], extra=[], topics=[], examples=[])
    for g in GROUPS:
        report(g, result)
    batches = [[r for r in result["main"] if (r["task"],r["candidate"],r["reference"]) == k]
               for k in MAIN]
    for rows, adjusted in zip(batches, holm([max(r["p"] for r in b) for b in batches])):
        assert [r["group"] for r in rows] == list(GROUPS)
        for row in rows:
            row.update(holm=adjusted)
            print(row["group"], row["task"], row["candidate"], row["reference"],
                  *(round(row[k]*1e6, 1) for k in ("delta","lo","hi")), "p_adj", round(adjusted,5))
    if save:
        for name, rows in result.items():
            with (HERE/(name+".csv")).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    run(parser.parse_args().save)
