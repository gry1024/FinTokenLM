"""Re-estimate the same model in each of 12 months. No held-out outcomes needed for this script."""

from __future__ import annotations
import os
import gc
import json
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from threadpoolctl import threadpool_limits
from engine.market import BASE, save, ROOT, GATE
from engine.runtime import signature
from exp.window import training, PATH, PERIODS, date
from exp.panel import Panel
from exp.build import export
import field_words.train as residual


def error_model(period, p, path, aux):
    # One process per training session. The same routines fit the December model.
    m = residual
    m.SEP, m.OCT, m.NOV, m.STOP = [date(period, j) for j in (-3, -2, -1, 0)]
    m.SOURCE = list(p.symbols)
    m.DEST = path
    path.mkdir(parents=True, exist_ok=True)
    m.ORIGIN = p.t
    m.TR = p.t < m.NOV
    m.VA = ~m.TR
    x = aux
    y = p.Y[:, 0].reshape(-1, len(p.symbols))
    # Variable selection and gate are fixed across periods.
    meta = json.loads((ROOT / "src/field_words/weights/schema.json").read_text())
    meta.update(
        unit=dict(zip(m.SOURCE, p.u.tolist())),
        train_rows=int(m.TR.sum() * x.shape[1]),
        validation_rows=int(m.VA.sum() * x.shape[1]),
        period=period,
    )
    m.direct(x, y)
    m.error_laws(x, y, meta)


def reestimate(period):
    start = time.time()
    stamp = PATH / period / "complete.json"
    if stamp.exists():
        return
    path = training(period)
    p = Panel(path)
    dest = PATH / period / "models"
    secondary = PATH / period / "errors"
    tr = p.time + 3900 <= date(period, -1)
    ca = (p.time >= date(period, -1)) & (p.time + 3900 <= date(period))
    print("fit", period, int(tr.sum()), int(ca.sum()), flush=True)
    if not (dest / "units.json").exists():
        export(p, dest, tr, ca)
        (dest / "units.json").write_text(json.dumps(dict(zip(p.symbols, p.u.tolist()))))
    with np.load(path) as z:
        aux = z["aux"]
    error_model(period, p, secondary, aux)
    info = dict(
        period=period,
        primary=signature(dest),
        auxiliary=signature(secondary),
        train=int(tr.sum()),
        reference=int(ca.sum()),
        maxlabel=int(np.max(p.time + 3900)),
    )
    stamp.write_text(json.dumps(info, indent=2))
    print("completed before evaluation", period, round(time.time() - start, 1), "s", flush=True)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    with threadpool_limits(2):
        for period in sys.argv[1:] or PERIODS:
            reestimate(period)
            gc.collect()
