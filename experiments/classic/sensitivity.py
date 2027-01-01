"""Exploratory post-table checks, no new training, no choice of winner at issue time."""

from __future__ import annotations

import json
import numpy as np

from summary import HERE, MAIN, ci, holm, serial, weights

REFERENCES = ("har", "logit", "linear", "rv", "tree", "x1", "x3")
MODELS = ("logit+w1", "ipdw", "x")


def comparisons(d):
    months = d["months"].astype("datetime64[M]").astype("datetime64[D]").astype("i8")
    index = np.searchsorted(months, d["day"], side="right") - 1
    n = np.bincount(index, weights=d["n"])
    loss = np.zeros((len(n), len(d["names"])))
    np.add.at(loss, index, d["loss"])
    w = weights(len(n), 2, 50000)
    names = list(d["names"])
    score = loss.sum(0) / n.sum()
    score_draw = (w @ loss) / (w @ n)[:, None]
    pairs = [(model, ref) for model in MODELS for ref in REFERENCES]
    a, b = np.array([(names.index(m), names.index(r)) for m, r in pairs]).T
    point = score[b] - score[a]
    draw = score_draw[:, b] - score_draw[:, a]
    se = draw.std(axis=0, ddof=1)
    q = np.quantile(np.max(abs((draw - point) / se), axis=1), 0.95)
    details = {}
    for j, (model, ref) in enumerate(pairs):
        details[model + "|" + ref] = dict(
            diff=point[j],
            individual=ci(draw[:, j]),
            family=[point[j] - q * se[j], point[j] + q * se[j]],
        )
    # Differences with the ex-post best *fixed* reader on each panel.
    # Bounds derive from all 21 marginal estimates jointly rather than
    # treating the best baseline selected on this panel as known in advance.
    strongest = min(REFERENCES, key=lambda s: score[names.index(s)])
    worst = {}
    for model in MODELS:
        values = [details[model + "|" + ref] for ref in REFERENCES]
        worst[model] = dict(
            diff=min(v["diff"] for v in values),
            bounds=np.min([v["family"] for v in values], axis=0),
        )
    return dict(strongest=strongest, critical=q, against_best=worst, all=details)


if __name__ == "__main__":
    summary = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    out = {}
    for name, data in summary.items():
        with np.load(HERE / (name + ".npz")) as d:
            out[name] = comparisons(d)
            print(name, out[name]["strongest"])
            for k, v in out[name]["against_best"].items():
                print(k, round(v["diff"] * 1e6), np.rint(v["bounds"] * 1e6).astype("i"))
            for k in ("logit+w1|har", "ipdw|har", "x|har", "ipdw|rv", "x|rv"):
                t = out[name]["all"][k]
                print(k, round(t["diff"] * 1e6), np.rint(t["individual"] * 1e6))
    if "transfer" in out:
        keys = [m + "|" + r for m, r in MAIN]
        p = [summary["transfer"]["pairs"][k]["p"] for k in keys]
        out["transfer"]["holm"] = dict(zip(keys, holm(p)))
        print(out["transfer"]["holm"])
    (HERE / "sensitivity.json").write_text(
        json.dumps(out, default=serial, separators=(",", ":")) + "\n"
    )
