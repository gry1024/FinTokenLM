"""Restore realized paths from observed packets, with at most one copy of each tick.

This module has no predictor. It cannot create a new forecast. It serves the
offline audit, the interactive replay and the post-maturity live scores.
"""

from __future__ import annotations
from pathlib import Path
from functools import cached_property
from collections import defaultdict
import sys, time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import ROOT, GATE, blocks, iso
from engine.feed import arrays
from engine.prospect import read, digest
from language.tape import prepare
from language.lexicon import Lexicon


def numeric(folder, suffix="json"):
    return sorted(
        (p for p in Path(folder).glob("*." + suffix) if p.stem.isdecimal()), key=lambda x: int(x.stem)
    )


class Observation:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.unit = read(ROOT / "src/models" / "units.json")
        self.spec = read(self.folder / "spec.json")
        self.names = self.spec["assets"]
        self.scales = np.asarray([self.unit[s] for s in self.names])
        self.gates = self.scales[:, 0] * GATE
        self.actual = {int(p.stem): read(p) for p in numeric(self.folder / "actual")}
        self.packets = numeric(self.folder / "data", "npz")
        self.latest = int(self.packets[-1].stem) if self.packets else 0

    @cached_property
    def grid(self):
        selected = {}
        for file in self.packets:
            packet = arrays(file)
            if packet["assets"].tolist() != self.names:
                raise ValueError(file)
            g = packet["g"]
            if (g[0, -1, 0] + 1) * 15 != int(file.stem):
                raise ValueError(file)
            # The first packet includes warm-up, subsequent packets cover the gap.
            i = int(g[0, 0, 0])
            selected[i] = g
        return selected

    @cached_property
    def spans(self):
        groups = []
        for start, g in sorted(self.grid.items()):
            if not groups or start > groups[-1][1]:
                groups.append([start, start + g.shape[1], [g]])
            else:
                take = groups[-1][1] - start
                if take < g.shape[1]:
                    groups[-1][-1].append(g[:, take:])
                    groups[-1][1] = start + g.shape[1]
        return [(a * 15, b * 15, np.concatenate(x, axis=1)) for a, b, x in groups]

    def cells(self, start, stop):
        for i, j, g in self.spans:
            if i <= start and stop <= j:
                return g[:, (start - i) // 15 : (stop - i) // 15]
        raise ValueError(f"Unavailable interval {iso(start)} to {iso(stop)}")

    def realized(self, t):
        # Return information for display or analysis only after it was settled.
        if t not in self.actual:
            return None
        obs = self.actual[t]
        if obs["assets"] != self.names or obs["asof_ms"] < (t + 3900) * 1000:
            raise ValueError("Settled record mismatch")
        core = self.cells(t + 285, t + 3900)
        price = core[:, :, 4]
        logret = 1e4 * np.diff(np.log(price), axis=1)
        rv = np.linalg.norm(logret, axis=1)
        if not np.allclose(rv, obs["rv"], atol=1e-7, rtol=1e-9):
            raise ValueError(f"reconstructed RV at {t}")
        count = core[:, 1:, 5].sum(1)
        n1 = count / 12 / self.scales[:, 2]
        n0 = self.cells(t - 3600, t)[:, :, 5].sum(1) / 12 / self.scales[:, 2]
        g0 = self.cells(t - 3615, t)
        v0 = np.linalg.norm(1.0e4 * np.diff(np.log(g0[:, :, 4]), axis=1), axis=1)
        net = logret.sum(1)
        truth = np.stack((rv / self.scales[:, 0], net / self.scales[:, 0], n1), axis=-1)
        return dict(
            rv=rv,
            count=count,
            y=rv / self.gates,
            net=net,
            levels=truth,
            ratio=(n1 + 0.2) / (n0 + 0.2),
            previous=v0 / self.gates,
            returns=logret.reshape(-1, 12, 20).sum(2),
            vol=np.linalg.norm(logret.reshape(-1, 12, 20), axis=2),
            trades=core[:, 1:, 5].reshape(-1, 12, 20).sum(2),
            at_start=price[:, 0],
            at_end=price[:, -1],
        )

    @cached_property
    def lexicon(self):
        return Lexicon()

    def sequence(self, t):
        """Full thirteen realized symbols. Index zero is the five-minute buffer."""
        if t not in self.actual:
            return None
        grid = self.cells(t - 3900, t + 3900)
        codes = []
        for g, u in zip(grid, self.scales):
            b, stamps = blocks(g)
            x, k, a, c = prepare(b, stamps, u)
            w = self.lexicon.encode(x[-13:], k[-13:])[3]
            codes.append(np.column_stack([c[-13:], w]))
        return np.stack(codes)


class Trial:
    def __init__(self, source, which="", until=None):
        self.source = source
        self.key = which
        self.folder = source.folder / which
        self.cfg = read(self.folder / "spec.json")
        self.pred = self.folder / ("pred" if which != "r8" else "")
        self.calls = self.folder / ("calls" if which != "r8" else "")
        self.first = self.cfg.get("first", source.spec["first"])
        self.last = self.cfg.get("last", source.spec["last"])
        self.planned = np.arange(self.first, self.last + 300, 300, dtype="i8")
        self.assets = source.names
        self.until = int(time.time()) if until is None else int(until)
        self.issued = {int(p.stem): read(p) for p in numeric(self.calls)}
        self.valid = sorted(
            t for t, c in self.issued.items() if self.accept(c) and c["issued_ms"] <= self.until * 1000
        )
        self.ready = [
            t
            for t in self.valid
            if t in source.actual and source.actual[t]["asof_ms"] <= self.until * 1000
        ]

    def accept(self, c):
        t = c["origin"]
        return c["valid"] and t * 1000 <= c["issued_ms"] < (t + 300) * 1000

    def data(self, t, keys=None):
        with np.load(self.pred / f"{t}.npz", allow_pickle=False) as z:
            return {k: z[k] for k in (keys if keys else z.files)}

    def status(self, t):
        if t in self.ready:
            return "settled"
        if t in self.valid:
            return "sealed"
        if t + 300 > self.until:
            return "open" if t <= self.until else "future"
        return "late" if t in self.issued else "absent"

    def summary(self):
        status = defaultdict(list)
        for stamp in self.planned:
            t = int(stamp)
            status[self.status(t)].append(t)
        elapsed = np.array([self.issued[t]["issued_ms"] / 1000.0 - t for t in self.valid])
        q = np.round(np.quantile(elapsed, [0.5, 0.9, 0.95, 1.0]), 3) if len(elapsed) else []
        return dict(
            start=self.first,
            last=self.last,
            plan=len(self.planned),
            sealed=len(self.valid),
            settled=len(self.ready),
            main_plan=int((self.planned % 3600 == 0).sum()),
            main_mature=sum(t % 3600 == 0 for t in self.ready),
            status=dict(status),
            lag=q,
            sha=digest(self.folder / "spec.json"),
        )

    def reconcile(self, files=False):
        """Check whether the current source, receipt and prediction bytes agree.
        A chain on the author's own computer is not an independent timestamp.
        """
        prev = digest(self.folder / "spec.json")
        total = 0
        if files:
            for k, h in self.cfg.get("files", {}).items():
                if digest(ROOT / k) != h:
                    raise ValueError("different bytes " + k)
        if self.key:
            if self.cfg.get("parent", digest(self.source.folder / "spec.json")) != digest(
                self.source.folder / "spec.json"
            ):
                raise ValueError("different parent study")
        for t, c in sorted(self.issued.items()):
            if c["origin"] != t or c["previous"] != prev:
                raise ValueError("receipt order " + str(t))
            if digest(self.pred / f"{t}.npz") != c["pred"]:
                raise ValueError("stored forecast " + str(t))
            if "data" in c and digest(self.source.folder / f"data/{t}.npz") != c["data"]:
                raise ValueError("input packet " + str(t))
            if "parent" in c and c["parent"] != digest(self.source.folder / f"calls/{t}.json"):
                raise ValueError("different source receipt")
            prev = digest(self.calls / f"{t}.json")
            if t in self.source.actual and not self.key and self.source.actual[t]["receipt"] != prev:
                raise ValueError("maturity receipt " + str(t))
            total += 1
        return dict(count=total, end=prev)
