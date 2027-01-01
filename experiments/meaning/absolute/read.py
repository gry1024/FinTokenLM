"""Offline reconstruction with NumPy, including all coefficient fits and weekly intervals.

From the project root run python -B meaning/absolute/read.py [--save].
"""
from pathlib import Path
import argparse
import csv
import sys
import os

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[3]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from meaning.absolute.model import HERE, GROUPS, FIELDS, packet, design, predict
from proof.read import Calendar, holm

MAIN = ("W/S", "W/C", "W/H", "L+W/L", "L+W/L+C", "L+W/L+S")
OTHER = ("W/mean", "W/L", "S/L", "C/L", "H/L", "G/L", "W/G",
         "L+S/L", "L+C/L", "L+G/L", "L+W/L+G")
EVENTS = ("rv", "trades")


def replay(group, fields=FIELDS, supplement=None):
    z = packet(group)
    n = len(z["t"])
    month, im = np.unique(z["t"].astype("datetime64[s]").astype("datetime64[M]"), return_inverse=True)
    ix = (im, z["asset"])
    with np.load(HERE / (group + ".npz")) as f:
        for name in ("assets", "t", "asset"):
            np.testing.assert_array_equal(z[name], f[name])
        np.testing.assert_array_equal(month.astype(str), f["months"])
        past, future = np.stack([f["volatility"], f["trades"]], axis=-1)
        gate, unit = f["gates"][ix], f["units"][ix]
        stats = f["stats"]
    p = {name: np.empty((n, 2)) for name in fields}
    for i, fit in enumerate(stats):
        rows = np.flatnonzero(im == i)
        x = design(past[rows], unit[rows], gate[rows], z["code"][rows])
        more = None if supplement is None else supplement(i)
        for name, value in predict(fit, x, fields, more):
            p[name][rows] = value
    # Maintain the clock API, using the first event for its optional high/low flag.
    z.update(past=past, future=future, gate=gate, unit=unit, previous=2 * (past[:, 0] > gate[:, 0]),
             labels=future > gate, months=month.astype(str), im=im)
    return z, p


def pair(clock, loss, group, key, task, mask=None):
    a, b = key.split("/")
    r = clock.paired(loss[a], loss[b], mask)
    weekly = r["blocks"]["168"]
    return dict(group=group, pair=key, task=task, rows=r["n"], left=r["model"], right=r["reference"],
                drop_pct=r["percent"], lo=weekly["percent"][0], hi=weekly["percent"][1], p=weekly["p"],
                markets_won=r["wins"], markets=r["assets"], months_won=sum(q is not None and q > 0 for q in r["monthly"]))


def action(group, task, key, p, y, j, clock):
    a, b = key.split("/")
    left, right = (p[name][:, j] >= .20 for name in (a, b))
    new, gone = left & ~right, ~left & right
    def interval(delta):
        total = clock.resample(clock.total(delta).sum(1))
        counts = clock.resample(clock.total(np.ones(len(y))).sum(1))
        return np.quantile(total * len(y) / counts, [.025, .975])
    change = new.astype(int) - gone
    hl, hh = interval(change * y)
    fl, fh = interval(change * ~y)
    return dict(group=group, task=task, pair=key, add_hits=(new & y).sum(), drop_hits=(gone & y).sum(),
                add_false=(new & ~y).sum(), drop_false=(gone & ~y).sum(), net_hits_lo=hl, net_hits_hi=hh,
                net_false_lo=fl, net_false_hi=fh)


def examples(group, z, p):
    # Earliest changed decisions of each kind. These illustrate the accounting only.
    for j, task in enumerate(EVENTS):
        prev, now = (p[k][:, j] >= .20 for k in ("L", "L+W"))
        for tag, changed in (("added", now & ~prev), ("removed", prev & ~now)):
            for correct in (True, False):
                rows = np.flatnonzero(changed & (z["labels"][:, j] == correct))
                if len(rows):
                    i = rows[0]
                    yield dict(group=group, task=task, change=tag, row=i, t=z["t"][i],
                        utc=str(z["t"][i].astype("datetime64[s]")), market=z["assets"][z["asset"][i]],
                        word=z["code"][i, 0], past=z["past"][i, j], line=z["gate"][i, j],
                        future=z["future"][i, j], event=int(correct),
                        **{k:p[k][i, j] for k in ("L", "L+W", "L+S", "L+C", "W")})


def score(g, out):
    z, p = replay(g)
    meta = dict(assets=z["assets"], hours=len(np.unique(z["t"])))
    clock = Calendar(meta, z, 168)
    y = z["labels"]
    out["examples"].extend(examples(g, z, p))
    err = {name: (value - y)**2 for name, value in p.items()}
    both = {k: v.mean(1) for k, v in err.items()}
    for key in MAIN + OTHER:
        out["pairs"].append(pair(clock, both, g, key, "both"))
    for j, task in enumerate(EVENTS):
        yes = y[:, j]
        high = z["past"][:, j] > z["gate"][:, j]
        one = {k: v[:, j] for k, v in err.items()}
        for k, loss in one.items():
            alert = p[k][:, j] >= .20
            out["scores"].append(dict(group=g, task=task, arm=k, rows=len(y), observed=int(yes.sum()),
                forecast=p[k][:, j].sum(), brier=loss.mean(), both=both[k].mean(), hits=(alert & yes).sum(),
                false=(alert & ~yes).sum()))
        for key in MAIN + OTHER:
            out["pairs"].append(pair(clock, one, g, key, task))
        for key in ("L+W/L", "L+W/L+C", "L+W/L+S", "L+W/L+G"):
            out["actions"].append(action(g, task, key, p, yes, j, clock))
            for label, pick in (("quiet", ~high), ("high", high)):
                out["state"].append(dict(**pair(clock, one, g, key, task, pick), prior=label,
                                         observed=yes[pick].sum()))

    for names, ix, split in ((z["months"], z["im"], "month"), (z["assets"], z["asset"], "asset")):
        for u, name in enumerate(names):
            pick = ix == u
            if np.any(pick):
                stats = {model: np.mean(loss[pick]) for model, loss in both.items()}
                out["slices"].append(dict(group=g, split=split, name=name, rows=pick.sum(),
                                          rv=y[pick, 0].sum(), trades=y[pick, 1].sum(), **stats))
    print(g, len(y), "realized frequencies", y.mean(0).round(5))


def run(save=False):
    out = {k: [] for k in ("pairs", "scores", "actions", "state", "slices", "examples")}
    for group in GROUPS:
        score(group, out)
    selected = [[r for r in out["pairs"] if r["pair"] == k and r["task"] == "both"] for k in MAIN]
    adj = holm([max(r["p"] for r in rows) for rows in selected])
    for rows, value in zip(selected, adj):
        support = value < .05 and all(r["lo"] > 0 for r in rows)
        reverse = value < .05 and all(r["hi"] < 0 for r in rows)
        for r in rows:
            r.update(holm=value, result="left" if support else "right" if reverse else "open")
        print(rows[0]["pair"], *(round(r["drop_pct"], 4) for r in rows),
              "adjusted p", round(value, 6), rows[0]["result"])
    if save:
        for filename, rows in out.items():
            fields = list(dict.fromkeys(k for r in rows for k in r))
            with (HERE / (filename + ".csv")).open("w", newline="") as stream:
                f = csv.DictWriter(stream, fields)
                f.writeheader()
                f.writerows(rows)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    run(parser.parse_args().save)
