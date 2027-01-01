"""Re-export the original sender-only reference tables. No receiver is opened."""

from __future__ import annotations

from data import RESULTS, periods, fit, observed, Contrast, cue, estimate, H, local
from receive import pack
from engine.market import save
from threadpoolctl import threadpool_limits
import numpy as np
import sys
from time import process_time

REFERENCES = ("W", "D5", "Grid")
FOLDER = RESULTS / "modern"


def export(m):
    s, lex, ctrl = fit("client", m)
    v, train = observed("client", m, s, "fit")
    u, test = observed("client", m, s, "send")
    # No recipient features needed. fit.L and all coefficients use v alone.
    stub = {k: v[k][H : H + 1, :1] for k in ("x", "z", "market")}
    stub.update(t=v["t"][:1], p=np.zeros((1, 1)))
    model = Contrast(v, stub)
    r = np.pi / (np.sqrt(3) * model.e.std())
    x = local(v)
    extra = {"base": s["base"]}
    with np.load(FOLDER / "wire" / f"{m}.npz") as z:
        for key in (
            "amp",
            "factor",
            "center",
            "beta",
            "bias",
            "J32_risk",
            "J32_dir",
            "cuts",
            "local_J32",
            "direction_J32",
        ):
            np.testing.assert_allclose(z[key], s[key], atol=1e-9, rtol=0)
        np.testing.assert_array_equal(u["t"], z["t"])
        np.testing.assert_array_equal(pack(test["ids"]["J32"]), z["frames"])
        np.testing.assert_allclose(x.mean(0), z["cross_mu"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(x.std(0).clip(0.015), z["cross_sd"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(r, z["cross_rate"], rtol=0, atol=1e-12)
        for key in ("J32", *REFERENCES):
            w = estimate(model, cue(key, train, s), "fixed5", None)
            lookup = s["direction_" + key] * w["beta"][0] - w["level"]
            if key == "J32":
                np.testing.assert_allclose(w["local"], z["cross_beta"], rtol=0, atol=1e-10)
                np.testing.assert_allclose(lookup, z["cross_lookup"], rtol=0, atol=1e-10)
            else:
                extra.update(
                    {
                        key + "_beta": w["local"],
                        key + "_lookup": lookup,
                        key + "_frames": pack(test["ids"][key]),
                        key + "_local": s["local_" + key],
                    }
                )
    extra["grid"] = s["grid"]
    save(FOLDER / "fixed" / f"{m}.npz", **extra)


if __name__ == "__main__":
    with threadpool_limits(1):
        for month in sys.argv[1:] or periods("client"):
            stamp = process_time()
            export(month)
            print(month, "J32 verified", round(process_time() - stamp, 2), "cpu s", flush=True)
