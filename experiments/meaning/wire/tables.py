"""The published W table and three fixed 32 x 66 controls, fit before the field trial."""

from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
from meaning.challenge.score import replace
from meaning.portable import table, quantize

if __name__ == "__main__":
    with np.load(HERE.parent / "data/fit-december.npz") as f:
        fit = dict(f)
    with np.load(HERE.parent / "challenge/december.npz") as f:
        human = dict(f)
    arrays = {k: table(replace(fit, human, "fit-december", k), 3) for k in ("C", "H")}
    arrays["S"] = table(fit, 4)
    arrays["mean"] = quantize(fit["cross"][0] / fit["gram"][0, 0])
    assert (HERE.parent / "W.u16").read_bytes() == table(fit, 3).tobytes()
    for k, v in arrays.items():
        path = HERE / (k + ".u16")
        if not path.exists():
            path.write_bytes(v.tobytes())
        assert path.read_bytes() == v.tobytes()
