"""Does replacing one member help? Three equal-cost choices; average losses."""

import numpy as np

from inference import pair


def replace(members, ref, y):
    """Use two seeds from ref and the remaining seed from each arm."""
    total = np.sum(members[ref], axis=-1, dtype=float)
    fixed = total / 3
    scores = {}
    jack = {}
    for name, x in members.items():
        probs = (total[..., None] - members[ref] + x) / 3
        loss = (probs - y[..., None]) ** 2
        jack[name] = 100 * (1 - np.nanmean(loss, axis=(0, 1)) / np.nanmean((fixed - y) ** 2))
        scores[name] = loss.mean(-1)
    return scores, jack


def compare(panel):
    out = {}
    for ref in ("raw", "base"):
        scores, jack = replace(panel.members, ref, panel.y)
        comparisons = [(k, ref) for k in scores if k != ref]
        if ref == "raw":
            comparisons += [
                ("word", "base"),
                ("word", "candle"),
                ("word", "soft"),
                ("word", "shape"),
            ]
        else:
            comparisons += [("word", "shape"), ("word", "soft")]
        stat = {a + "/" + b: pair(scores[a], scores[b], panel.t) for a, b in comparisons}
        out[ref] = dict(change=stat, bySeed=jack)
    return out
