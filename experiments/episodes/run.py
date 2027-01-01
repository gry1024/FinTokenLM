"""Hourly shock concentration and episode attribution using only the saved rows."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[1]) / _sub)) if (Path(HERE.parents[1]) / _sub).is_dir() else None
from proof.read import Calendar, load

GROUPS = ("cohort", "early", "transfer")
COMPARISONS = (("T", "T0"), ("T", "R"), ("T", "X"), ("mix", "X"), ("mix", "no_word"))
STATES = ("quiet", "cooling", "high", "missing")
FACTS = ("below", "first", "repeat", "left")
LEVEL = 0.20


def utc(t):
    return str(np.datetime64(int(t), "s"))[:13] + ":00Z"


def interval(values, mass=.95):
    t = (1 - mass) / 2
    v = values[np.isfinite(values)]
    return np.quantile(v, [t, 1 - t]) if v.size else None


def json_value(x):
    if isinstance(x, np.generic):
        return x.item()
    return x.tolist()


def build(meta, z):
    """History uses 'previous' only. Episode tags are exclusively ex post."""
    t = z["t"].astype("i8")
    market = z["asset"]
    month = t.astype("datetime64[s]").astype("datetime64[M]")
    high, yes = z["previous"] > 1, z["y"] > 1
    state = np.where(high, 2, 3)
    phase = np.zeros(len(yes), "i1")
    pair = np.full(len(yes), -1)
    pause = np.zeros(len(yes), bool)
    right = np.zeros(len(yes), bool)
    offset = 0
    for j in np.unique(market):
        ids = np.flatnonzero(market == j)
        stops = np.flatnonzero(
            (np.diff(t[ids]) != 3600) | (month[ids[1:]] != month[ids[:-1]])
        ) + 1
        for rows in np.split(ids, stops):
            # Historical rolling-hour flags at the current and preceding origin.
            prev, now = rows[:-1], rows[1:]
            state[now] = np.where(high[now], 2, high[prev])
            ix = np.flatnonzero(yes[rows])
            if not len(ix):
                continue
            # Group consecutive hits, permitting one pause. Endpoints separated
            # by missing records belong to distinct runs even for a 2h gap.
            starts = np.r_[0, np.flatnonzero(np.diff(ix) > 2) + 1]
            stops_at = np.r_[starts[1:] - 1, len(ix) - 1]
            span = np.repeat(np.arange(len(starts)), stops_at - starts + 1)
            valid = ix[starts] >= 2
            pair[rows[ix]] = span + offset
            phase[rows[ix]] = np.where(valid[span], 2, 3)
            phase[rows[ix[starts[valid]]]] = 1
            right[rows[ix]] = (ix[stops_at] + 2 >= len(rows))[span]
            offset += len(starts)
            pause[rows[ix[:-1][np.diff(ix) == 2] + 1]] = True
    return state, phase, pair, pause, right


def alerts(p, phase, eid):
    """Assign the episode credit to the first actual alert of each known run."""
    alarm = p >= LEVEL
    hit = alarm & (phase > 0)
    first = alarm & (phase == 1)
    eligible = np.flatnonzero(hit & (phase != 3))
    unique = np.zeros(len(alarm), bool)
    unique[eligible[np.unique(eid[eligible], return_index=True)[1]]] = True
    return dict(alarm=alarm, hit=hit, unique=unique, first=first)


def decompose(v, groups):
    counts = np.bincount(groups)
    return np.bincount(groups, weights=v)[groups] / counts[groups]


def scores(p, y, hour, cell):
    err = p - y
    h = decompose(err, hour)
    g = decompose(err, cell)
    centered = p - decompose(p, cell)
    truth = y - decompose(y, cell)
    return dict(
        all=err**2,
        common=h**2,
        status=(g - h)**2,
        within=(err - g)**2,
        spread=centered**2,
        cov=-2 * centered * truth,
    )


def ordering(p, y, cell, meta):
    """Pair every crossing with every non-crossing in its own UTC/state cell."""
    q = np.argsort(cell, kind="stable")
    begin = np.r_[0, np.cumsum(np.bincount(cell))]
    yes = np.flatnonzero(y)
    upto = begin[cell[yes] + 1]
    left = begin[cell[yes]]
    # At most one row per asset per UTC hour.
    r = left[:, None] + np.arange(len(meta["assets"]))
    ii, jj = np.nonzero(r < upto[:, None])
    a = yes[ii]
    b = q[r[ii, jj]]
    keep = ~y[b]
    a, b = a[keep], b[keep]
    return a, {k: (v[a] > v[b]) + .5 * (v[a] == v[b]) for k, v in p.items()}


def counts(a, b, y, d):
    up, down = a & ~b, b & ~a
    return dict(
        n=len(a), events=int(y.sum()), gain=d.sum(),
        added=int((up & y).sum()), missed=int((down & y).sum()),
        false_added=int((up & ~y).sum()), false_saved=int((down & ~y).sum()),
    )


class Panel:
    def __init__(self, group):
        meta, z = load(group)
        self.meta = meta
        self.t = z["t"].astype("i8")
        self.asset = z["asset"]
        self.y = z["y"] > 1
        self.ratio = z["y"]
        self.previous = z["previous"]
        self.clock = Calendar(meta, z, 168)
        self.state, self.phase, self.eid, self.pause, self.right = build(meta, z)
        self.cells = self.clock.row * len(STATES) + self.state
        p = self.p = {
            a: z["p__" + b].astype("d")
            for a, b in (("T", "word"), ("T0", "base"), ("R", "ratio"), ("X", "raw"))
        }
        p.update(mix=.75 * p["X"] + .25 * p["T"], no_word=.75 * p["X"] + .25 * p["T0"])
        self.score = {
            k: scores(v, self.y, self.clock.row, self.cells) for k, v in p.items()
        }
        self.alarm = {k: alerts(v, self.phase, self.eid) for k, v in p.items()}
        self.all = np.ones(len(self.y), bool)
        self.first_quiet = (self.phase == 1) & (self.state == 0)
        self.severe = self.first_quiet & (self.ratio > 2)
        wide = self.hourly(self.ratio > 2)
        also = self.hourly(self.y)
        at = np.lexsort((np.arange(len(wide)), -also, -wide))[0]
        self.center = self.t[0] + self.clock.hours[at] * 3600
        self.outside = (self.t < self.center - 84 * 3600) | (self.t >= self.center + 84 * 3600)
        self.masks = dict(all=self.all, severe=self.severe, first_quiet=self.first_quiet,
                          drop_peak=self.outside, pause=self.pause)
        self.masks.update({s: self.state == i for i, s in enumerate(STATES)})
        self.masks.update({s: self.phase == i for i, s in enumerate(FACTS)})
        self.den = {k: self.draw(v) for k, v in self.masks.items()}
        a, self.order = ordering(p, self.y, self.cells, meta)
        self.rankhour = self.clock.row[a]
        self.rankden = self.draw(np.ones(len(a)), self.rankhour)

    def hourly(self, v, rows=None):
        ids = self.clock.row if rows is None else rows
        return np.bincount(ids, weights=v, minlength=self.meta["hours"])

    def draw(self, v, rows=None):
        return self.clock.resample(self.hourly(v, rows))

    def stat(self, x, mask="all"):
        valid = self.masks[mask]
        d = self.den[mask]
        if not valid.any():
            return dict(n=0)
        draws = self.draw(x * valid)
        scale = d > 0
        m = draws[scale] / d[scale]
        return dict(n=int(valid.sum()), d=x[valid].mean(), ci=interval(m), wider=interval(m, .975),
                    contribution=x[valid].sum() / len(x))

    def peak(self):
        during = self.t == self.center
        return dict(
            utc=utc(self.center), n=int(during.sum()), events=int(self.y[during].sum()),
            over_two=int((self.ratio[during] > 2).sum()),
            excluded=int((~self.outside).sum()),
            begins=utc(self.center - 84 * 3600), ends_exclusive=utc(self.center + 84 * 3600),
        )

    def delete_best_week(self, d):
        h = np.zeros(self.clock.n)
        h[self.clock.hours] = self.hourly(d)
        total = np.r_[0., h.cumsum()]
        start = int(np.argmax(total[168:] - total[:-168]))
        t = self.t[0] + start * 3600
        drop = (self.t >= t) & (self.t < t + 168 * 3600)
        return dict(start=utc(t), ends_exclusive=utc(t + 168 * 3600), excluded=int(drop.sum()),
                    contribution=d[drop].sum() / len(d), remaining=d[~drop].mean())

    def mean(self, model):
        x = self.score[model]
        a = self.alarm[model]
        h = a["hit"]
        return dict(
            brier=x["all"].mean(), p=self.p[model].mean(), checks=int(a["alarm"].sum()),
            tp=int(h.sum()), fp=int(a["alarm"].sum()-h.sum()),
            first=int(a["first"].sum()), later=int((a["unique"] & ~a["first"]).sum()),
            repeat=int((h & ~a["unique"] & (self.phase != 3)).sum()),
            left_hits=int(h[self.phase == 3].sum()), pairs_correct=self.order[model].sum(),
            severe_hits=int(h[self.severe].sum()), first_quiet_hits=int(h[self.first_quiet].sum()),
            severe_probability=self.p[model][self.severe].mean() if self.severe.any() else None,
        )

    def compare(self, name, ref):
        a, b = self.score[name], self.score[ref]
        delta = {key: b[key] - a[key] for key in a}
        d = delta["all"]
        tests = {k: self.stat(d, k) for k in self.masks}
        tests["all"]["pct"] = 100 * d.sum() / b["all"].sum()
        split = {k: self.stat(v) for k, v in delta.items() if k != "all"}
        # Decomposition is over all rows. Conditioning on outcomes is diagnostic.
        difference = self.order[name] - self.order[ref]
        denominator = self.rankden
        eligible = denominator > 0
        change = self.draw(difference, self.rankhour)[eligible] / denominator[eligible]
        rank = dict(n=len(difference), gain=difference.sum(),
                    pp=100 * difference.mean(), ci_pp=interval(100 * change))
        alarm, old = self.alarm[name], self.alarm[ref]
        checks = alarm["alarm"].astype(int) - old["alarm"]
        savings = {}
        for key in ("hit", "unique", "first"):
            units = 5 * (alarm[key].astype(int) - old[key]) - checks
            st = self.stat(units)
            savings[key] = dict(units=units.sum(), ci=st["ci"] * len(units))
        detail = []
        for history, s in enumerate(STATES):
            for status, u in enumerate(FACTS):
                mask = (self.state == history) & (self.phase == status)
                item = counts(alarm["alarm"][mask], old["alarm"][mask], self.y[mask], d[mask])
                detail.append(dict(history=s, outcome=u, **item))
        total = counts(alarm["alarm"], old["alarm"], self.y, d)
        return dict(
            slices=tests, split=split, rank=rank, money=savings, actions=total, detail=detail,
            worst_deletion=self.delete_best_week(d),
        )

    def examples(self):
        a, b = self.alarm["T"]["alarm"], self.alarm["T0"]["alarm"]
        selectors = {
            "new_first": (a & ~b) & self.first_quiet, "lost_first": (b & ~a) & self.first_quiet,
            "extra_false": (~self.y & a & ~b) & (self.state == 0),
            "withdrawn_false": (~self.y & b & ~a) & (self.state == 0),
            "strong_first": self.severe, "broadest": self.t == self.center,
        }
        names = np.asarray(self.meta["assets"])[self.asset]
        out = {}
        for key, mask in selectors.items():
            valid = np.flatnonzero(mask)
            if not len(valid):
                out[key] = None
                continue
            weight = -self.ratio if key in ("strong_first", "broadest") else np.zeros(len(a))
            i = valid[np.lexsort((names[valid], self.t[valid], weight[valid]))[0]]
            rows = np.flatnonzero((names == names[i]) & (np.abs(self.t - self.t[i]) <= 7200))
            trail = [
                dict(t=utc(self.t[j]), before=self.previous[j], y=self.ratio[j],
                     state=STATES[self.state[j]], phase=FACTS[self.phase[j]],
                     **{k: v[j] for k, v in self.p.items()}) for j in rows
            ]
            same = self.cells == self.cells[i]
            peers = dict(n=same.sum(), events=self.y[same].sum(),
                         **{k: v[same].mean() for k,v in self.p.items()})
            out[key] = dict(symbol=names[i], at=utc(self.t[i]), path=trail, same_state=peers)
        return out

    def run(self):
        y = self.y
        group = np.bincount(self.cells)
        summary = dict(
            name=self.meta["group"], first=utc(self.t[0]), last=utc(self.t[-1]), n=len(y),
            events=y.sum(), hours=self.meta["hours"], asset_count=len(np.unique(self.asset)),
            singletons=(group == 1).sum(), first_quiet=self.first_quiet.sum(), severe=self.severe.sum(),
            partial_hours=(self.phase == 3).sum(), partial_segments=len(np.unique(self.eid[self.phase == 3])),
            right_censored_starts=int(((self.phase == 1) & self.right).sum()),
            peak=self.peak(), arms={k: self.mean(k) for k in self.p},
            pairs={k + "-" + b: self.compare(k, b) for k, b in COMPARISONS},
        )
        return summary


def write(group):
    panel = Panel(group)
    report = panel.run()
    examples = panel.examples()
    for k, r in report["pairs"].items():
        rows = r["slices"]
        print(group, k, report["n"], report["events"], {
            m: round(float(rows[m]["d"]) * 1e6, 1) for m in ("all", "quiet", "drop_peak")
        }, "within", round(float(r["split"]["within"]["d"]) * 1e6, 1))
    with (HERE / (group + "-cells.csv")).open("w", encoding="utf-8", newline="") as handle:
        for i, (name, pair) in enumerate(report["pairs"].items()):
            detail = pair.pop("detail")
            if i == 0:
                writer = csv.DictWriter(handle, fieldnames=["pair", *detail[0]])
                writer.writeheader()
            for row in detail:
                writer.writerow(dict(pair=name, **row))
    for name, data in (("summary", report), ("cases", examples)):
        (HERE / f"{group}-{name}.json").write_text(
            json.dumps(data, ensure_ascii=False, default=json_value, allow_nan=False, indent=1) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("groups", nargs="*", help="defaults to cohort early transfer")
    args = cli.parse_args()
    for item in args.groups or GROUPS:
        if item not in GROUPS + ("prior",):
            cli.error("unknown study")
        write(item)
