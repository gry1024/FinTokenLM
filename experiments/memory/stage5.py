"""Decode each month's hard ID to its training profile before soft routing."""

import numpy as np
from scipy.special import softmax

from matched import matched
from stage4 import OUT, PERIODS, book, local, normalize, panel, report, update


def soft_id(d, tag):
    ref = book(PERIODS[0]).d
    ctr = ref[tag]
    square = np.sum(ctr**2, axis=-1)
    distance = square[:, None] + square[None, :] - 2 * ctr @ ctr.T
    tau = np.median(np.sort(distance, axis=1)[:, 1])
    months = d["t"].astype("datetime64[s]").astype("datetime64[M]")
    out = []
    for m in np.unique(months):
        source = book(str(m)).d
        if tag == "book":
            x = (source["profile"] - ref["center"]) * ref["factor"]
            key = "w"
        else:
            x = (source["shape"] * source["xsd"] + source["xmean"] - ref["xmean"]) / ref["xsd"]
            key = "shape"
        gain = 2 * x @ ctr.T - square
        tab = normalize(softmax(2 * gain / tau, axis=-1), 0.01).astype("f")
        out.append(tab[d[key][months == m, :, -1]])
    return np.concatenate(out)


def run():
    d = panel()
    t, y = d["t"], d["y"]
    with np.load(OUT / "fourth.npz") as z:
        q = z["local"]
        out = {k: z[k] for k in ("local", "w", "zsoft")}
    for name, key in [("wsoft", "book"), ("shapesoft", "shape")]:
        x = soft_id(d, key)
        out[name] = local(q, update(t, q, y, x), "other")
    for name, key in [("wreset", "w"), ("shapereset", "shape")]:
        x = np.eye(32, dtype="f")[d[key][..., -1]]
        out[name] = local(q, update(t, q, y, x, reset=True), "other")
    pred, support = matched(t, q, y, d["w_id"][..., -1])
    out.update(pred)
    report(d, out, "local")
    print("matched")
    report(d, out, "nearP")
    print("mass", np.quantile(support["mass"], [0.05, 0.25, 0.5, 0.75, 0.95]))
    np.savez(OUT / "fifth.npz", **out)


if __name__ == "__main__":
    run()
