"""Replay a second opinion budget from the shipped rows. No model fitting or network."""

from __future__ import annotations
import argparse
import base64
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from proof.read import Calendar, holm, test

PRIMARY = ("X", "base", "repeat", "shape", "ratio")
THRESHOLD = 0.20


def ask(p):
    """The entire dispatch rule. No labels, second opinion or roster needed."""
    return (p >= 0.10) & (p < 4 / 15)


def mix(p, q):
    return (3 * p + q) / 4


def unpack(file):
    return json.loads(file.read_text(encoding="utf8").strip().split("=", 1)[1].rstrip(";"))


class Panel:
    """Decode X first. Freeze all dispatch masks before decoding any other forecast."""

    def __init__(self, group):
        self.group = group
        self.meta = m = unpack(ROOT / "data/proof/data" / (group + ".js"))
        path = ROOT / "site/data/pending.js"
        ext = unpack(path) if path.exists() else {}
        self.complete = group in ext
        self.pending = ext.get(group, [])
        self.n = int(m["n"])
        self.names = np.array(m["assets"])
        self.t, self.asset = (self.read(k).astype("i8") for k in ("t", "asset"))
        self.p = p = self.read("p__raw")
        self.hours, self.row, self.size = np.unique(self.t, return_inverse=True, return_counts=True)
        selected = ask(p)
        self.how = {"X": np.zeros(len(p), bool), "word": selected}
        for arm in PRIMARY[1:]:
            self.how[arm] = selected
        self.how.update(safe=p < 4 / 15, full=np.ones(len(p), bool))
        if self.complete:
            k = self.totals(selected)
            self.how["random"] = k[self.row] / self.size[self.row]
            for kind, score in (("high", -p), ("near", abs(p - THRESHOLD))):
                order = np.lexsort((self.names[self.asset], score, self.t))
                start = np.r_[0, np.cumsum(self.size[:-1])]
                take = np.zeros(len(p), bool)
                take[order] = np.arange(len(p)) - start[self.row[order]] < k[self.row[order]]
                self.how[kind] = take

    def read(self, key):
        a = self.meta["columns"][key]
        blob = gzip.decompress(base64.b64decode(a["bytes"]))
        main = np.frombuffer(blob, dtype=np.dtype(a["dtype"]).newbyteorder("<"))
        # Pending rows have no outcome. The X' forecast is unavailable on them as well.
        return np.r_[main.astype(float), [r.get(key, np.nan) for r in self.pending]]

    def totals(self, a):
        return np.bincount(self.row[:len(a)], weights=a, minlength=len(self.hours))

    def show(self, stamp, opening, settle):
        t = int(np.datetime64(stamp.removesuffix("Z"), "s").astype("i8"))
        ix = np.flatnonzero(self.t == t)
        if not len(ix):
            raise ValueError("起报时间不在本组整点内")
        take = self.how["word"]
        print(stamp, "UTC", "候选", len(ix), "追加", int(take[ix].sum()))
        if not self.complete:
            print("只收到已结算行。末轮候选名单未知。")
        head = "市场        X        询问"
        if opening or settle:
            q = self.read("p__word")
            head += "    T        最终     提醒"
        if settle:
            actual = self.read("y")
            head += "    实际/线   节省   事后复核大分歧"
        print(head)
        for i in ix[np.argsort(self.names[self.asset[ix]])]:
            p = self.p[i]
            line = f"{self.names[self.asset[i]]:9} {p:7.2%}  {int(take[i]):4}"
            if opening or settle:
                final = mix(p, q[i]) if take[i] else p
                shown = f"{q[i]:.2%}" if take[i] else "—"
                line += f"   {shown:>7}  {final:7.2%}  {int(final >= THRESHOLD):4}"
            if settle:
                change = int(final >= THRESHOLD) - int(p >= THRESHOLD)
                saved = change * (5 * int(actual[i] > 1) - 1)
                other = p < .10 and q[i] > .50
                note = f"{actual[i]:8.3f}   {saved:+4}" if i < self.n else "未结算"
                line += "   " + note + (f"      T={q[i]:.2%}  全问={mix(p, q[i]):.2%}" if other else "")
            print(line)


def analyze(panel, call_cost=0.0, batch_cost=0.0):
    z, p, n = panel, panel.p, panel.n
    y = z.read("y")
    event = (y[:n] > 1).astype(float)
    x = (p >= THRESHOLD).astype(float)
    xloss = (p[:n] - event) ** 2
    clock = Calendar(z.meta, dict(t=z.t, asset=z.asset, previous=np.zeros(len(p))), 168)
    clock_draw = clock.resample

    def estimate(hourly):
        return hourly.sum(), clock_draw(hourly)

    def rate(a, b, scale=1, primary=False):
        v = float(scale * a[0] / b[0])
        ok = b[1] > 0
        ci, pval = test(scale * a[1][ok] / b[1][ok], v)
        return dict(mean=v, ci=ci, p=pval) if primary else dict(mean=v, ci=ci)

    settled = estimate(z.totals(np.ones(n)))
    issued = estimate(z.size)
    brier = estimate(z.totals(xloss))
    q = z.read("p__word")
    full = (mix(p, q) >= THRESHOLD).astype(float)
    changed = abs(full - x)
    count = estimate(z.totals(changed[:n]))
    summary = dict(group=z.group, n=n, events=int(event.sum()), hours=len(z.hours),
                   roster_complete=z.complete, issued=len(p), pending=len(z.pending),
                   unit_cost=call_cost, batch_cost=batch_cost,
                   changes=int(count[0]), methods={}, paired={}, examples={})
    acts, losses, margins, spend = {}, {}, {}, {}
    for name, which in z.how.items():
        second = z.read("p__" + name) if name in PRIMARY[1:] else q
        pred = mix(p, second)
        act = (pred >= THRESHOLD).astype(float)
        # The random policy averages losses and decisions over draws, never probabilities.
        delta = which * (act - x)
        action = acts[name] = x + delta
        loss = losses[name] = xloss + which[:n] * ((pred[:n] - event)**2 - xloss)
        h = z.totals(which)
        calls = np.rint(h).astype(int)
        batches = (calls > 0).astype(int)
        bill = spend[name] = calls * call_cost + batches * batch_cost
        s = z.totals(delta[:n] * (5 * event - 1))
        margins[name] = s
        head = delta[:n]
        row = summary["methods"][name] = dict(
            calls=int(calls.sum()), hourly_batches=int(batches.sum()),
            over_eighth=int((calls * 8 > z.size).sum()),
            call_pct=rate(estimate(calls), issued, 100),
            p95=int(np.quantile(calls, 0.95, method="higher")), peak=int(calls.max()),
            checks=float(action[:n].sum()), hits=float(action[:n] @ event),
            added=float(np.maximum(head, 0) @ event), lost=float(np.maximum(-head, 0) @ event),
            extra=float(head.sum()), saved=float(s.sum()),
            per_1000=rate(estimate(s), settled, 1000),
            after_fees=float((s - bill).sum()),
            after_per_1000=rate(estimate(s - bill), settled, 1000),
            brier=float(loss.mean()), brier_gain=rate(estimate(z.totals(xloss - loss)), brier, 100))
        if calls.sum():
            row["max_unit"] = rate(estimate(s), estimate(calls))
            row["max_batch"] = rate(estimate(s), estimate(batches))
        if z.complete and np.isfinite(second[n:]).all():
            # Extreme outcomes for the unobserved last decision of each departing market.
            u = delta[n:]
            row["pending_delta"] = float(u.sum())
            row["sensitivity"] = [float(s.sum() + f(-u, 4 * u).sum()) for f in (np.minimum, np.maximum)]
        if name in ("word", "safe", "full", "near", "high", "random") and count[0]:
            kept = z.totals(which[:n] * changed[:n])
            row["kept"] = float(kept.sum())
            row["retained_pct"] = rate(estimate(kept), count, 100)

    # Pairing uses exactly the same market-hours and random calendar positions.
    for name in acts:
        if name == "word":
            continue
        s = margins["word"] - margins[name]
        adjusted = s - spend["word"] + spend[name]
        row = summary["paired"][name] = dict(
            saved=float(s.sum()), per_1000=rate(estimate(s), settled, 1000, name in PRIMARY),
            after_fees=float(adjusted.sum()), after_per_1000=rate(estimate(adjusted), settled, 1000),
            brier_gain=rate(estimate(z.totals(losses[name] - losses["word"])),
                             estimate(z.totals(losses[name])), 100))
    primary = [summary["paired"][name] for name in PRIMARY]
    for row, p_adj in zip(primary, holm([r["per_1000"]["p"] for r in primary])):
        row.update(holm=p_adj, supported=bool(p_adj < 0.05 and row["per_1000"]["ci"][0] > 0))

    word = summary["methods"]["word"]
    summary["engineering"] = (bool(word["calls"] * 8 <= len(p) and word.get("retained_pct", {}).get("mean", 0) >= 95)
                              if z.complete and count[0] else None)
    summary["exception"] = dict(
        low=int((p[:n] < .1).sum()), exceptions=int(((p[:n] < .1) & (changed[:n] > 0)).sum()),
        other_majority=int(((p[:n] < .1) & (q[:n] > .5)).sum()),
        missed_hits=int(((p[:n] < .1) & (changed[:n] > 0)) @ event),
        bad_high=int(((p[:n] >= 4/15) & (changed[:n] > 0)).sum()))
    low = (p[:n] < .1) & (changed[:n] > 0)
    diff = acts["word"][:n] - x[:n]
    months = z.hours.astype("datetime64[s]").astype("datetime64[M]")
    summary["months"] = {}
    for m in np.unique(months):
        h = months == m
        rows = h[z.row]
        scored = rows[:n]
        summary["months"][str(m)] = dict(
            issued=int(rows.sum()), n=int(scored.sum()), calls=int(z.how["word"][rows].sum()),
            changed=int(changed[:n][scored].sum()), kept=int(abs(diff[scored]).sum()),
            extra=int(diff[scored].sum()), net_hits=int(diff[scored] @ event[scored]),
            saved=int(margins["word"][h].sum()))
    for key, mask in (("added_hit", (diff > 0) & (event == 1)), ("added_false", (diff > 0) & (event == 0)),
                      ("saved_false", (diff < 0) & (event == 0)), ("lost_hit", (diff < 0) & (event == 1)),
                      ("skipped", low), ("largest_skipped", p[:n] < .10)):
        candidates = np.flatnonzero(mask)
        if len(candidates):
            i = int(candidates[0])
            if key == "largest_skipped":
                i = int(candidates[np.argmax(mix(p[candidates], q[candidates]))])
            summary["examples"][key] = dict(asset=str(z.names[z.asset[i]]), origin=int(z.t[i]),
                utc=str(np.datetime64(int(z.t[i]), "s")), p=float(p[i]), q=float(q[i]),
                mix=float(mix(p[i], q[i])), called=bool(z.how["word"][i]), outcome=float(y[i]))
    return summary


def display(r):
    def fmt(a):
        return f"{a['mean']:+.3f} [{a['ci'][0]:+.3f}, {a['ci'][1]:+.3f}]"
    print(r["group"], "在报", r["issued"], "已结算", r["n"], "待结算", r["pending"], "整点", r["hours"])
    if not r["roster_complete"]:
        print("缺少末轮名单。调用数只含已结算行，停用同轮同数量的对照。")
    print("第二位读者     调用   批次   加查   加命中  失命中   净省      每千净省和95%区间            Brier降幅%")
    for k, a in r["methods"].items():
        print(f"{k:10} {a['calls']:8} {a['hourly_batches']:5} {a['extra']:7.1f} {a['added']:7.1f} "
              f"{a['lost']:7.1f} {a['saved']:7.1f}    {fmt(a['per_1000']):28} {fmt(a['brier_gain'])}")
    w = r["methods"]["word"]
    print("按需 T 相对 X，调用占比%", fmt(w["call_pct"]), "保留提醒变动", w.get("kept"), "/", r["changes"])
    print("按需 T 相对 X，单次打平", round(w["max_unit"]["mean"], 7),
          "按所设费率扣费后净省", round(w["after_fees"], 3), "每千", fmt(w["after_per_1000"]))
    for k, v in r["paired"].items():
        print(f"T 对 {k:8} 每千净省 {fmt(v['per_1000'])}   Holm {v.get('holm', '—')}"
              f"   扣费后净省 {v['after_fees']:+.2f}")
    for k, v in r["examples"].items():
        print(k, v["utc"], v["asset"], "X %.2f%% T %.2f%%" % (v["p"]*100, v["q"]*100))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=["transfer", "prior"])
    cli.add_argument("--json", type=Path, help="write the summary to a file")
    cli.add_argument("--call-cost", type=float, default=0, help="per market-hour second reader fee")
    cli.add_argument("--batch-cost", type=float, default=0, help="fixed fee per nonempty second batch")
    cli.add_argument("--stamp", help="one UTC hour, e.g. 2025-08-01T14:00")
    cli.add_argument("--open", action="store_true", help="show requested answers")
    cli.add_argument("--settle", action="store_true", help="also show the observed outcomes")
    args = cli.parse_args()
    panel = Panel(args.group)
    if args.stamp:
        panel.show(args.stamp, args.open, args.settle)
    else:
        result = analyze(panel, args.call_cost, args.batch_cost)
        display(result)
        if args.json:
            args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                 encoding="utf8")
