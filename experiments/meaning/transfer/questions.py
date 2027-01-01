"""Fit twenty-two single-question decoders using the same development history."""

import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
from engine.market import save
from meaning.transfer.freeze import load, ORIGIN
from meaning.revision.learn import new_prob, samples


def fit():
    _, models, _ = load()

    def proposals(word):
        x, _, y = samples("late", ORIGIN, word)
        return new_prob(x, models["V"])[:, 44:].astype("d"), y[:, 44:]

    p, _ = proposals(True)
    cut = np.quantile(p, np.arange(1, 32) / 32, axis=0)
    p, y = proposals(False)
    info = {"threshold": cut}
    for b in (2, 3, 4, 5, 8, 0):
        m = 1 << (b or 5)
        n = np.zeros((m, 22), "i4")
        z = n.copy()
        for j in range(22):
            h = (
                np.rint((m - 1) * p[:, j]).astype(int)
                if b
                else np.searchsorted(cut[:, j], p[:, j], side="right")
            )
            n[:, j] = np.bincount(h, minlength=m)
            z[:, j] = np.bincount(h, minlength=m, weights=y[:, j])
        info["n" + str(b)] = n
        info["z" + str(b)] = z
    save(HERE / "per_question.npz", **info)
    print(n.sum(0)[0], "observation times per question", flush=True)


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        fit()
