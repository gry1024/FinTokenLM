"""Replay three original receipts and a later, explicitly retrospective active alarm."""

import base64
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[4]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import ROOT, GATE, iso, utc
from language.reader import Reader
from studio import watch


def unpack(item):
    buf = base64.b64decode(item["bytes"])
    return np.frombuffer(buf, dtype=item["dtype"]).reshape(item["shape"])


def replay():
    torch.set_num_threads(2)
    reader = Reader(json.loads((ROOT / "src/models/units.json").read_text()), arms=("word", "base", "raw"))
    samples = ROOT / "samples/receipts"
    for path in sorted(samples.glob("ASTR-1*.json")):
        ticket = json.loads(path.read_text())
        info = ticket["info"]
        g, future = (np.asarray(ticket[k]) for k in ("past_15s", "future_15s"))
        res = reader.forecast({"ASTR": g})
        plan = watch.forecast(reader, g, res)
        result = watch.resolve(g, future, info["gate"])
        counts = []
        # Even though these three origins do not require plans, replay all paths for comparison.
        for arm in ("word", "base"):
            source = unpack(ticket["pred"][arm + "_ar_samples"])[0, :, 0]
            values = GATE * np.linalg.norm(watch._paths(reader, res, arm)[:, 1:], axis=1)
            assert np.allclose(values, source, rtol=1e-6)
            count = int((values > GATE).sum())
            assert count == round(384 * float(unpack(ticket["pred"][arm + "_ar_prob"])[0]))
            counts.append(count)
        assert abs(result["rolling"][-1] * info["gate"] - ticket["answer"]["rv"]) < 1e-7
        print("receipt", iso(info["t"]), round(plan["past_ratio"], 6), plan["active"], counts)

    # The 15:00 origin is a reconstruction. The market archive catches up after an interruption.
    t = utc("2026-12-31T15:00")
    with np.load(ROOT / "data/live/data/1798746900.npz") as data:
        bars = data["g"][data["assets"].tolist().index("ASTR")]
    hist = np.vstack([g, future[future[:, 0] < bars[0, 0]], bars[bars[:, 0] * 15 < t]])[-6000:]
    res = reader.forecast({"ASTR": hist})
    start = perf_counter()
    plan = watch.forecast(reader, hist, res)
    print("retrospective", iso(t), "plan-only milliseconds", round(1000 * (perf_counter() - start)))
    target = bars[bars[:, 0] * 15 >= t][:260]
    result = watch.resolve(hist, target, info["gate"])
    print(json.dumps(dict(plan=plan, result=result), allow_nan=False))


if __name__ == "__main__":
    replay()
