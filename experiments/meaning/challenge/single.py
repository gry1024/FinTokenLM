"""Only one five-bit field is read. Match the one-word probability precision exactly."""
from __future__ import annotations

import json
import numpy as np

from score import (
    HERE, DATA, GROUPS, FAMILIES, replace, load, Calendar, losses, masks, holm, write_csv
)
from meaning.portable import UNIT, STEPS, table


def score(group):
    release = group == "blind"
    meta, z = load(group)
    clock = Calendar(meta, z, 168)
    file = ("december" if release else group) + ".npz"
    with np.load(DATA / file) as f:
        assert all(np.array_equal(f[k], z[k]) for k in ("t", "asset"))
        ids = f["codes"]
        y = np.unpackbits(f["labels"], count=66, axis=1)
    with np.load(HERE / file) as f:
        codes = {k: f[k] for k in ("C", "H", "active")}
    with np.load(HERE / ("december.npz" if release else "readers.npz")) as f:
        stored = dict(f)
    period = z["t"].astype("datetime64[s]").astype("datetime64[M]")
    names = ("alone", "C", "H", "past")
    family = {k: np.empty((len(y), 3, 5), "f") for k in names}
    unweighted = {k: np.empty(len(y), "d") for k in names}
    for m in meta["months"]:
        take = np.ones(len(y), bool) if release else period == np.datetime64(m)
        fit = "fit-december" if release else m
        with np.load(DATA / (fit + ".npz")) as f:
            d = dict(f)
        assert d["end"] <= z["t"][take].min()
        w = table(d, 3)
        if release:
            issued = np.fromfile(HERE.parent / "W.u16", "<u2").reshape(32, 66)
            assert np.array_equal(w, issued)
            w = issued
        tabs = {
            "alone": (w, ids[take, 3]),
            "past": (table(d, 4), ids[take, 4]),
            **{k: (table(replace(d, stored, fit, k), 3), codes[k][take]) for k in ("C", "H")},
        }
        for k, (prob, column) in tabs.items():
            p = prob[column].astype(float) / UNIT
            target = y[take]
            family[k][take] = losses(p, target)
            unweighted[k][take] = np.square(p - target).mean(1)
    metrics = {
        k: dict(average=v.mean(dtype=float), grid=v.mean(0, dtype=float).tolist())
        for k, v in family.items()
    }
    pairs, detail = {}, []
    rows = masks(codes)
    for label, sel, metric in [
        ("all", "all", slice(None)),
        ("equal66", "all", None),
        ("no_jump", "all", slice(0, 4)),
        ("no_jump", "dense", slice(0, 4)),
        *((f, "all", slice(i, i + 1)) for i, f in enumerate(FAMILIES)),
    ]:
        val = unweighted if metric is None else {
            k: v[:, :, metric].mean((1, 2), dtype=float) for k, v in family.items()
        }
        for ref in ("C", "H", "past"):
            stat = clock.paired(val["alone"], val[ref], rows[sel])
            post = stat["blocks"]["168"]
            if label == "all":
                pairs["alone/"+ref] = stat
                print(group, ref, round(stat["percent"], 4), np.round(post["percent"], 4),
                      stat["wins"], stat["assets"], flush=True)
            detail.append(dict(
                group=group, sample=sel, task=label, pair="alone/"+ref, n=stat["n"],
                markets=stat["assets"], wins=stat["wins"], model=stat["model"],
                reference=stat["reference"], absolute=stat["absolute"], pct=stat["percent"],
                low=post["percent"][0], high=post["percent"][1], p=post["p"],
            ))
    return dict(n=len(ids), metrics=metrics, pairs=pairs), detail


def main():
    panels, rows = {}, []
    for group in ("blind", *GROUPS):
        panels[group], detail = score(group)
        rows.extend(detail)
    tests = {}
    for key in ("alone/C", "alone/H"):
        stats = [panels[g]["pairs"][key]["blocks"]["168"] for g in GROUPS]
        tests[key] = dict(max_p=max(v["p"] for v in stats),
                          positive=all(v["percent"][0] > 0 for v in stats))
    for record, adjusted in zip(tests.values(), holm([v["max_p"] for v in tests.values()])):
        record.update(holm=adjusted, supported=adjusted < .05 and record["positive"])
    print("historical", tests)
    write_csv("single.csv", rows)
    out = dict(families=FAMILIES, horizons=STEPS, panels=panels, joint=tests)
    (HERE / "single.json").write_text(json.dumps(out, allow_nan=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
