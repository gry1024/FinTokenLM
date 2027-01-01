"""Read the workstation's own, exported observation. No network or cache needed."""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from hashlib import sha256
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import iso
from tape import encode_15s, predict


def explain(ticket, destination=None, recompute=False):
    with Path(ticket).open(encoding="utf-8") as f:
        r = json.load(f)
    z = r["info"]
    cutoff = z["t"]
    print(
        z["asset"],
        iso(cutoff),
        "UTC",
        ("issued" if z["valid"] else "invalid"),
        round((cutoff + 300) - z["issued"] / 1000, 3) if z["issued"] else "unknown",
        "s before target",
    )
    past = np.array(r["past_15s"], dtype="d")
    past[:, 0] *= 15
    if past[0, 0] != cutoff - 90000 or past[-1, 0] != cutoff - 15:
        raise ValueError("wrong information window")
    data = encode_15s(past, z["asset"], z["u"])
    if sha256(data).hexdigest() != z["packet"]:
        raise ValueError("the reconstructed behavior file differs from this receipt")
    if destination:
        destination.write_bytes(data)
    if recompute:
        import torch

        torch.set_num_threads(2)
        g = predict(data)
        for k, v in g["arms"].items():
            print(
                k,
                "forecast",
                round(z["p"][k], 8),
                "computed",
                round(v["p"], 8),
                "sampled",
                round(v["p_generated"], 8),
            )
        if "watch" in z:
            from language.reader import Reader
            from studio import watch

            reader = Reader({z["asset"]: np.asarray(z["u"])})
            history = np.array(r["past_15s"], dtype=float)
            prediction = reader.forecast({z["asset"]: history})
            check = watch.forecast(reader, history, prediction)
            if "bands" in z:
                from studio.ranked import endpoint

                new = endpoint(prediction)
                if new["reference"] != z["bands"]["reference"]:
                    raise ValueError("calibration table has changed")
                for k in ("word", "base", "direct", "raw", "candle"):
                    for key in ("p", "p_adj", "band", "adj"):
                        if not np.allclose(new[k][key], z["bands"][k][key], atol=2e-5):
                            raise ValueError(f"calibrated read differs for {k}/{key}")
                    print(
                        "hour interval",
                        k,
                        np.round(new[k]["band"][:2], 2),
                        "adjusted",
                        np.round(new[k]["adj"][:2], 2),
                        "bp",
                    )
            print("alarm now", check["active"], "minimum", 5 * check["lower"], "min")
            for k, v in check["plans"].items():
                expected = z["watch"]["plans"][k]
                if v["minutes"] != expected["minutes"] or not np.allclose(
                    v["curve"], expected["curve"], atol=0.00002
                ):
                    raise ValueError("recomputed schedule differs for " + k)
                print("planned", k, v["minutes"], "min")
    if not r["answer"]:
        print("No outcome was available when the file was saved.")
        return
    future = np.array(r["future_15s"], dtype="d")
    if len(future) != 260 or not np.all(future[:, 0] * 15 == cutoff + np.arange(260) * 15):
        raise ValueError("wrong answer window")
    # The 20th 15s cell ends when the target starts.
    moves = 1e4 * np.diff(np.log(future[19:, 4]))
    rv = np.linalg.norm(moves)
    event = rv > z["gate"]
    print("actual", round(rv, 5), "bp, line", round(z["gate"], 5), "bp,", event)
    if "watch" in z and z["watch"]["active"]:
        from studio import watch

        final = watch.resolve(np.array(r["past_15s"], dtype=float), future, z["gate"])
        minutes = final["actual_minutes"]
        print("needed", minutes, "min")
        for k, v in z["watch"]["plans"].items():
            delta = v["minutes"] - minutes
            print("cost", k, max(delta, -4 * delta))
    for k, x in z["p"].items():
        print(k, "Brier", round(float((x - float(event)) ** 2), 8))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ticket", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--predict", action="store_true")
    a = p.parse_args()
    explain(a.ticket, a.out, a.predict)
