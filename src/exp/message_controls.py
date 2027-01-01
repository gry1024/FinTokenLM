"""Strong cross-asset control messages, re-estimated within each calendar fold."""

from __future__ import annotations
from pathlib import Path
import sys, json

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from threadpoolctl import threadpool_limits
from engine.market import GATE, BASE, CACHE, ROOT, utc
from engine.relay import normalize, lognorm, common, signals, hour
from engine.runtime import Engine
from engine.codec import forecast
from engine.law import survival
from exp import public_controls, free_controls
from exp.window import PATH, PERIODS, date


def bits(h):
    leaders = np.isin(BASE, ["BTC", "ETH"])
    pressure = (h[:, :, 6] > 0).mean(1) >= 0.5
    levels = common(h)
    accelerated = levels[:, 8] > levels[:, 14]
    large = (h[:, leaders, 3] > 0).all(1)
    return (pressure * 4 + accelerated * 2 + large).astype("u1")


def build(period):
    out = PATH / period / "public.json"
    if out.exists():
        return
    if period == "blind":
        engine = Engine()
        book = ROOT / "src/relay" / "market.json"
        source = CACHE / "fields" / "dense.npz"
        start, stop = utc("2026-11-01"), utc("2026-12-01")
    else:
        engine = Engine(PATH / period / "models")
        book = PATH / period / "market.json"
        source = PATH / period / "train.npz"
        start, stop = date(period, -1), date(period)
    cfg = json.loads(book.read_text())
    with np.load(source) as z:
        times = z["t"]
        idx = (times >= start) & (times + 3900 <= stop)
        cols = [list(z["assets"]).index(k) for k in BASE]
        t = times[idx]
        x = z["x"][idx][:, cols]
        y = z["y"][idx][:, cols, 0]
    h = signals(x, engine.names)
    q = forecast(engine.models["trade"], x.reshape(-1, x.shape[-1]), engine.names)
    r = survival(q, np.log(np.maximum(y.ravel(), 1.0e-8))).mean(0).reshape(y.shape)
    spec = public_controls.fit(h, t, r, BASE, cfg)
    local = normalize(h, t, cfg["individual"])
    epsilon = -lognorm(r) - np.asarray(cfg["time_shift"])[hour(t), None] - local @ cfg["local_beta"]
    rules = public_controls._empirical(bits(h), epsilon)
    free = {k: free_controls.fit(h, t, r, BASE, cfg, tier=k) for k in ("stack", "public40")}
    payload = dict(control=spec, free=free, rules=rules)
    out.write_text(json.dumps(payload, separators=(",", ":")))
    print(period, len(t), len(spec["laws"]), t[-1] + 3900 <= stop, flush=True)


if __name__ == "__main__":
    with threadpool_limits(2):
        for p in sys.argv[1:] or [*PERIODS, "blind"]:
            build(p)
