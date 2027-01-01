"""Save the deployment mapping from September and October–November only."""

from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import ROOT, save
from dispatch.run import model, fit

if __name__ == "__main__":
    target = ROOT / "src/models" / "dispatch.npz"
    lex, ctrl = model("blind", "blind")
    d = fit("blind", "blind", lex, ctrl)
    print("calibrated", d["calibrated_at"], len(d), flush=True)
    if target.exists():
        import numpy as np

        with np.load(target) as base:
            for k, v in d.items():
                np.testing.assert_allclose(base[k], v, atol=2e-8, rtol=1e-6)
        print("reproduced")
    else:
        save(target, **d)
