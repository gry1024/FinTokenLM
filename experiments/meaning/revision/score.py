"""Decode genuinely new asset-months. Save words, strict outcomes and teacher scores."""

from __future__ import annotations
from pathlib import Path
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
from engine.market import save
from cohort import panel
from meaning.read import losses
from meaning.revision.obtain import PANEL, FOLDER, path, months, info, OUT
from meaning.revision.learn import OUTPUT, ARMS, ORIGIN, encode, design, targets, load_fit


def run(g):
    group = "revision-" + g
    names = info(path(g))["assets"]
    results = []
    for m in months(g)[4:]:
        print("evaluating", m, flush=True)
        lex = panel.lexicon(ORIGIN[g], m)
        models = load_fit(m)
        for i, a in enumerate(names):
            batch = panel.retrieve(group, a, m)
            if batch is None:
                continue
            (b, t, u), ix, h = batch
            # Endpoint prices in the last 31 hours of the previous month precede current-month closes.
            close = []
            for r in (str(np.datetime64(m, "M") - 1), m):
                with np.load(FOLDER(g) / "cells" / f"{a}-{r}.npz") as f:
                    c = f["g"][19::20]
                    close.append(c[-372:] if r != m else c)
            c = np.concatenate(close)
            assert np.array_equal(c[:, 0] * 15 + 15, t)
            x, hand = design(b, t, u, ix)
            ids, soft = encode(x, hand, lex, models)
            outcomes = targets(b, u, ix, c[:, 4])
            # Store average per-label-group scores for uncompressed teacher diagnostics.
            raw = np.stack([losses(p.astype("d"), outcomes) for p in soft], axis=1)
            results.append(
                dict(
                    t=h.astype("<u4"),
                    asset=np.full(len(h), i, "u1"),
                    codes=ids,
                    labels=np.packbits(outcomes, axis=1),
                    teachers=raw.mean((2, 3)).astype("<f4"),
                )
            )
    data = {k: np.concatenate([v[k] for v in results]) for k in results[0]}
    order = np.lexsort([data["asset"], data["t"]])
    save(
        OUTPUT / (g + ".npz"),
        assets=np.asarray(names),
        arms=np.array(ARMS),
        **{k: v[order] for k, v in data.items()},
    )
    print(g, len(order), flush=True)


if __name__ == "__main__":
    for group in PANEL:
        if not (OUT / (group + "-coverage.json")).is_file():
            raise RuntimeError("incomplete archive")
        for m in months(group)[4:]:
            if not (OUTPUT / "fit" / (m + ".npz")).is_file():
                raise RuntimeError("missing fit for " + m)
    with threadpool_limits(2):
        for g in PANEL:
            run(g)
