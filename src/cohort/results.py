"""Pairwise losses, common masks and time blocks for pre-specified replication.

The historical panel is left in its calendar shape. NaNs represent unavailable
labels and have zero weight in every method. No common shock is split across
markets, and closing prices at month-end do not become targets in the next fold.
"""

from __future__ import annotations
import sys, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from scipy.special import expit
from engine.market import CACHE, GATE
from engine.codec import predicted_cdf, GRID
from cohort.panel import store, periods
from study.stats import paired, write, holm, decisive, align, starts, sums, scores, calibration
from study.evidence import inputs

V1 = ("word", "base", "raw", "raw_word", "soft", "shape", "candle")
SAME = ("vol", "risk", "ratio")
ALT = ("M", "M+D", "M+d", "M+O", "M+o", "F", "F+O", "F+o")


def clip(group, m):
    if group != "blind":
        with np.load(store(group) / m / "context.npz") as z:
            return dict(z)
    with np.load(CACHE / "combination" / m / "client.npz") as z:
        d = {k: z[k] for k in z.files if k.startswith(("risk__", "speed__")) or k in ("t", "assets")}
        y = z["y"]
        d["y"] = y[..., 0]
        d["speed"] = y[..., 1]
        d["n0"] = y[..., 3]
        d["n1"] = y[..., 2]
        for key in ("word", "shape", "past", "n", "vol", "risk", "ratio", "count"):
            d["id__" + key] = z[key]
    before = []
    for s in d["assets"]:
        b, t, u = inputs(m, "client", str(s))
        idx = np.searchsorted(t, d["t"])[:, None] + np.arange(-11, 1)
        before.append(np.linalg.norm(b[idx, 11], axis=1) / (GATE * u[0]))
    d["previous"] = np.column_stack(before)
    return d


def data(group, m, task):
    if task == "context":
        return clip(group, m)
    if task == "order":
        with np.load(CACHE / "ordered" / group / (m + ".npz")) as z:
            return {
                k.replace("y", "outcome") if k == "y" else k: z[k]
                for k in z.files
                if not k.startswith("coef__")
            }
    if task == "dispatch":
        path = CACHE / "dispatch" / group / (m + ".npz")
        with np.load(path) as z:
            return {
                k: z[k]
                for k in z.files
                if k.startswith("p__") or k in ("t", "assets", "outcomes", "side", "valid")
            }
    if task == "same" and group in ("client", "blind"):
        with np.load(CACHE / "same_price" / m / "client.npz") as z:
            return {
                k: z[k]
                for k in z.files
                if k in ("t", "assets", "y")
                or k.startswith(("brier__", "p__", "crps__", "ipd__", "tail__"))
            }
    if task in ("v1", "ar") and group in ("client", "blind"):
        if group == "blind":
            name = "blind" if task == "v1" else "blind-ar"
            path = CACHE / "src/language/score" / (name + ".npz")
        else:
            name = "client-transformer" if task == "v1" else "client-ar"
            path = CACHE / "evaluation" / m / (name + ".npz")
        with np.load(path) as z:
            assets = z["assets" if group == "client" else "symbols"]
            d = dict(t=z["t"], assets=assets, y=z["actual"][..., 0].astype(float) / GATE)
            if task == "ar":
                for arm in ("word", "base"):
                    for key in (
                        "vol_crps",
                        "vol_mae",
                        "vol_coverage",
                        "vol_above90",
                        "p",
                        "up",
                        "brier",
                        "direction",
                        "count_crps",
                        "return_crps",
                        "tail",
                    ):
                        d[key + "__" + arm] = z[arm + "_" + key]
            else:
                for arm in V1:
                    if group == "blind":
                        par = z[arm + "_pars"]
                        law = predicted_cdf(par).reshape(len(assets), -1, len(GRID)).transpose(1, 0, 2)
                        fields = dict(scores(law, d["y"]), p=z[arm], ipd=z[arm + "_ipd"])
                        d.update({k + "__" + arm: v for k, v in fields.items()})
                    else:
                        for key in (
                            "p",
                            "ipd",
                            "crps",
                            "brier",
                            "tail",
                            "p90",
                            "pin90",
                            "over90",
                            "nll",
                        ):
                            d[key + "__" + arm] = z[key + "__" + arm]
            return d
    with np.load(store(group) / m / (task + ".npz")) as z:
        return {
            k: z[k]
            for k in z.files
            if k in ("t", "assets", "y", "outcome")
            or k.startswith(
                (
                    "p__",
                    "ipd__",
                    "crps__",
                    "brier__",
                    "tail__",
                    "nll__",
                    "over90__",
                    "pin90__",
                    "p90__",
                    "vol_",
                    "up__",
                    "direction__",
                    "count_crps__",
                    "return_crps__",
                    "strength__",
                    "rhythm__",
                    "motion__",
                    "seeds__",
                    "seed_crps__",
                )
            )
        }


def panel(group, task):
    months = ["blind"] if group == "blind" else periods(group)
    rows = {}
    for j, m in enumerate(months):
        d = data(group, m, task)
        if j == 0:
            names = d["assets"].tolist()
        if names != d.pop("assets").tolist():
            raise ValueError("roster changed")
        for k, v in d.items():
            rows.setdefault(k, []).append(v)
        rows.setdefault("month", []).append(np.full(len(d["t"]), j))
    return dict(
        assets=names, months=list(months), **{k: np.concatenate(v, axis=0) for k, v in rows.items()}
    )


def join(context, d, task):
    if context["assets"] != d["assets"] or not np.array_equal(d["t"], context["t"]):
        raise ValueError(f"{task} origins")
    if "y" in d:
        if not np.allclose(d["y"], context["y"], equal_nan=True, atol=1.0e-5):
            raise ValueError(f"{task} target")
    if "outcome" in d:
        ok = np.isfinite(context["y"])
        if not np.array_equal(np.isfinite(d["outcome"]), ok) or not np.array_equal(
            d["outcome"][ok], context["y"][ok] > 1.0
        ):
            raise ValueError(f"{task} outcome")
    for k, v in d.items():
        if k.startswith("p__") and not np.array_equal(np.isfinite(v), np.isfinite(context["y"])):
            raise ValueError(f"{task} invalid {k} coverage")
    return d


def state_interaction(a, b, high, t, block=168, reps=6000):
    # Joint block draws also retain missing rows. Multiplication by False
    # does not remove NaN; restrict the support explicitly first.
    ix, n = align(t)
    j = starts(n, block, reps, 22017 + block)
    ok = np.isfinite(a) & np.isfinite(b)
    diff = np.where(ok, b.astype(float) - a, 0)

    def draw(mask):
        mask = mask & ok
        totals = np.zeros(n)
        count = np.zeros(n)
        totals[ix] = (diff * mask).sum(1)
        count[ix] = mask.sum(1)
        weights = sums(count, j, block)
        return np.divide(sums(totals, j, block), weights, out=np.full(reps, np.nan), where=weights > 0)

    sim = draw(high) - draw(~high)
    sim = sim[np.isfinite(sim)]
    effect = diff[ok & high].mean() - diff[ok & ~high].mean()
    return dict(
        effect=effect,
        ci=np.quantile(sim, [0.025, 0.975]),
        p=(1 + np.sum(abs(sim - effect) >= abs(effect))) / (1 + len(sim)),
    )


def ratio(x, y):
    a, b = float(np.nansum(x, dtype=float)), float(np.nansum(y, dtype=float))
    return 100 * (1 - a / b) if b > 0 else None


class Experiment:
    def __init__(self, group):
        self.group = group
        self.info = panel(group, "context")
        self.t = self.info["t"]
        self.y = self.info["y"].astype(float)
        self.target = (self.y > 1.0).astype(float)
        self.target[~np.isfinite(self.y)] = np.nan
        self.high = self.info["previous"] > 1.0
        self.month = self.info["month"]
        self.nm = len(self.info["months"])
        self.result = dict(
            group=group,
            months=self.info["months"],
            assets=self.info["assets"],
            hours=len(self.t),
            n=int(np.isfinite(self.y).sum()),
            events=int(np.nansum(self.target)),
            high=int(np.sum(self.high)),
            losses={},
            pairs={},
        )

    def read(self, task):
        return join(self.info, panel(self.group, task), task)

    def prob(self, p):
        return (p.astype(float) - self.target) ** 2

    def summary(self, z):
        select = np.isfinite(self.y)
        for k, v in z.items():
            if not k.startswith("p__"):
                continue
            a = k[3:]
            p = v[select].astype(float)
            y = self.y[select]
            row = dict(
                brier=float(self.prob(v)[select].mean()),
                mean=float(p.mean()),
                alerts=int((p >= 0.2).sum()),
                caught=int(((p >= 0.2) & (y > 1)).sum()),
                calibration=calibration(p, y),
            )
            for name in (
                "ipd",
                "nll",
                "crps",
                "tail",
                "over90",
                "pin90",
                "direction",
                "vol_crps",
                "vol_above90",
                "vol_coverage",
                "return_crps",
                "count_crps",
                "strength",
                "rhythm",
                "motion",
            ):
                if name + "__" + a in z:
                    row[name] = float(np.mean(z[name + "__" + a][select], dtype=float))
            self.result["losses"][a] = row

    def compare(self, z, a, b, metric="brier", tag="", sel=None, show=False):
        if metric == "brier":
            x, y = self.prob(z["p__" + a]), self.prob(z["p__" + b])
        else:
            x, y = z[metric + "__" + a], z[metric + "__" + b]
        mask = np.isfinite(self.y)
        if sel is not None:
            mask = mask & sel
        x, y = np.where(mask, x, np.nan), np.where(mask, y, np.nan)
        item = paired(x, y, self.t)
        item["monthly"] = [ratio(x[self.month == j], y[self.month == j]) for j in range(self.nm)]
        item["by_asset"] = [ratio(x[:, i], y[:, i]) for i in range(x.shape[1])]
        if metric == "brier":
            u, v = z["p__" + a][mask], z["p__" + b][mask]
            item["decisions"] = decisive(u, v, self.y[mask], 10.0, 0.5)
            delta = u.astype(float) - v
            correction = 2 * delta * ((self.y[mask] > 1.0) - v)
            item["benefit"] = 100 * correction.sum() / np.nansum(y)
            item["cost"] = 100 * (delta**2).sum() / np.nansum(y)
            if "seeds__" + a in z and "seeds__" + b in z:
                item["seeds"] = [
                    ratio(self.prob(q)[mask], self.prob(r)[mask])
                    for q, r in zip(
                        z["seeds__" + a].transpose(2, 0, 1), z["seeds__" + b].transpose(2, 0, 1)
                    )
                ]
        key = tag + metric + ":" + a + "/" + b
        self.result["pairs"][key] = item
        if show:
            print(
                self.group,
                key,
                round(item["percent"], 4),
                np.round(item["blocks"]["168"]["percent"], 3),
                item["wins"],
                flush=True,
            )
        return item

    @staticmethod
    def adjust(items):
        p = holm([v["blocks"]["168"]["p"] for v in items])
        for v, q in zip(items, p):
            v["holm"] = q

    def context(self):
        z = {"p__" + k[6:]: v for k, v in self.info.items() if k.startswith("risk__")}
        self.summary(z)
        self.adjust(
            [
                self.compare(z, "past+word", b, show=True)
                for b in ("past", "past+shape", "past+ratio", "past+vol")
            ]
        )
        for b in ("past+risk", "past+long", "past+time", "past+minute", "past+n", "word"):
            self.compare(z, "past+word", b)
        self.adjust(
            [self.compare(z, "past+" + k, "past", show=False) for k in ("risk", "ratio", "shape", "vol")]
        )

    def tables(self, task):
        z = self.read(task)
        self.summary(z)
        target, main, extra = {
            "hierarchy": (
                "r+h+w",
                ["r+h", "r+h+shape", "r+h+vol", "r+h+shuffle"],
                ["r+w", "r+h+manual", "r+h+ratio", "r+h+risk", "r+h+w.centered"],
            ),
            "brief": (
                "w_slope",
                ["w_bag", "w_shuffle"],
                ["w_ipd", "w_tuples", "vol_slope", "shape_slope"],
            ),
            "slope": (
                "w_slope",
                ["w_bag", "w_shuffle", "w_last"],
                ["vol_slope", "shape_slope", "w_clock32", "w_variation"],
            ),
        }[task]
        self.adjust([self.compare(z, target, b, show=True) for b in main])
        for b in extra:
            self.compare(z, target, b, show=True)
        if task == "hierarchy":
            self.compare(z, "r+h+w.centered", "r+h", show=True)
            self.compare(z, "r+w", "r+h")
        else:
            for a in ("vol", "shape"):
                self.compare(z, a + "_slope", a + "_bag")
        for suffix, state in (("high:", self.high), ("normal:", ~self.high)):
            self.compare(z, target, main[0], tag=suffix, sel=state)

    def order(self):
        z = self.read("order")
        self.summary(z)
        for suffix, state in (("high:", self.high), ("normal:", ~self.high)):
            for b in ("w__bag", "w__positions", "w__last", "state", "shape__next", "vol__next"):
                self.compare(z, "w__next", b, tag=suffix, sel=state)
            a = self.prob(z["p__w__next"])
            b = np.mean([self.prob(z["p__w__random" + str(s)]) for s in (47, 131, 509)], axis=0)
            self.result["pairs"][suffix + "brier:w__next/random"] = paired(
                np.where(state, a, np.nan), np.where(state, b, np.nan), self.t
            )

    def sequence(self, task):
        z = self.read(task)
        if task == "same":
            z.update(self.read("v1"))
        self.summary(z)
        if task in ("v1", "future"):
            self.adjust(
                [self.compare(z, a, b, show=True) for a, b in [("word", "base"), ("raw_word", "raw")]]
            )
            # V2 supplies the shape and soft controls alongside X only.
            controls = ("candle", "raw", "shape", "soft") if task == "v1" else ("candle", "raw")
            tests = [("word", b) for b in controls] + [
                ("raw", "candle"),
                ("raw_word", "raw"),
            ]
            if task == "future":
                tests += [("raw_word", b) for b in ("raw_soft", "raw_shape")]
                tests += [("x+delta", b) for b in ("raw", "raw_soft", "x+obs", "x+delta_soft")]
                tests += [("x+order", b) for b in ("raw", "x+U", "x+order_soft")]
                tests += [("x+U", "raw"), ("x+obs", "raw")]
            more = [("word", "base"), ("raw_word", "raw")]
        elif task == "equal":
            tests = (
                [("M+D", b) for b in ("M", "M+d")]
                + [("F+O", b) for b in ("F", "F+o")]
                + [("M+O", b) for b in ("M", "F", "M+o")]
                + [("F", "M")]
            )
            more = []
        elif task == "same":
            for metric in ("brier", "ipd"):
                self.adjust([self.compare(z, "word", b, metric, show=True) for b in SAME])
            for b in SAME:
                self.compare(z, "word", b, "crps")
                self.compare(z, "word", b, "tail")
            return
        else:
            tests, more = [], []
        for a, b in tests:
            if "brier:" + a + "/" + b not in self.result["pairs"]:
                self.compare(z, a, b, show=True)
        for a, b in sorted(set(tests + more)):
            for metric in ("ipd", "crps", "tail", "pin90"):
                self.compare(z, a, b, metric)
        for suffix, state in (("high:", self.high), ("normal:", ~self.high)):
            for a, b in more + ([("word", "raw"), ("word", "candle")] if task == "v1" else tests[:2]):
                self.compare(z, a, b, tag=suffix, sel=state)

    def ar(self):
        z = self.read("ar")
        self.summary(z)
        for suffix, state in (("", None), ("high:", self.high), ("normal:", ~self.high)):
            for k in ("vol_crps", "brier", "tail", "return_crps", "count_crps", "direction"):
                self.compare(
                    z, "word", "base", k, suffix, state, show=k in ("brier", "vol_crps", "tail")
                )
        p = self.result["pairs"]["high:vol_crps:word/base"]
        q = state_interaction(z["vol_crps__word"], z["vol_crps__base"], self.high, self.t)
        p["holm"], q["holm"] = holm([p["blocks"]["168"]["p"], q["p"]])
        self.result["interaction"] = q

    def run(self, task):
        if task in ("ar", "context", "order"):
            getattr(self, task)()
        elif task in ("hierarchy", "slope", "brief"):
            self.tables(task)
        else:
            self.sequence(task)
        write(store(self.group) / ("summary-" + task + ".json"), self.result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=["client", "blind", "early", "cohort"])
    p.add_argument(
        "tasks",
        nargs="+",
        choices=[
            "v1",
            "future",
            "equal",
            "same",
            "ar",
            "context",
            "hierarchy",
            "slope",
            "brief",
            "order",
        ],
    )
    a = p.parse_args()
    for task in a.tasks:
        Experiment(a.group).run(task)
