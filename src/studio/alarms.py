"""Attach actual rolling volatility to the frozen duration forecasts used in the browser."""

from __future__ import annotations

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
import numpy as np
from cohort.panel import store, periods
from proof.build import pack
from recovery.read import observations, GROUPS

MODELS = (
    "v1_word",
    "v1_base",
    "gru_word",
    "gru_base",
    "gru_raw",
    "gru_candle",
    "gru_shape",
    "gru_soft",
    "table",
)


def words(group, month, f):
    """Recover the actual twelve historical words under the dictionary active at this origin."""
    import cohort.observations as roster
    from cohort.panel import test_names
    from transfer.obtain import names
    from prior.obtain import names as oldest
    from language.stream import LENGTH
    from language.tape import prepare

    roster.test_names = lambda g: (
        names() if g == "transfer" else oldest() if g == "prior" else test_names(g)
    )
    p = roster.Panel(group, month)
    ids = np.zeros((len(f["t"]), 12, 4), dtype="u1")
    seen = np.zeros(len(ids), dtype=bool)
    for name, (b, stamps, u), ix, t in p.observations:
        dest = np.flatnonzero(f["asset"] == p.assets.index(name))
        if not len(dest):
            continue
        j = np.searchsorted(t, f["t"][dest])
        assert np.array_equal(t[j], f["t"][dest])
        # Use identical warm-up and input bounds as Panel.sequence.
        start = ix[0] - (LENGTH - 1) - 72
        sub = slice(start, ix[-1] + 14)
        x, k, _, c = prepare(b[sub], stamps[sub], u)
        rows = ix[j, None] - start + np.arange(-11, 1)
        ids[dest, :, :3] = c[rows]
        key = np.unique(rows.ravel())
        full = np.zeros(len(k), dtype="u1")
        full[key] = p.lex.encode(x[key], k[key])[3]
        ids[dest, :, 3] = full[rows]
        seen[dest] = True
    assert seen.all()
    fields = p.lex.d["fields"].tolist()
    sel = [fields.index(k) for k in ("amplitude12>1.3", "count12>1.75", "jump12>0.5", "body12>0")]
    return ids, p.lex.d["profile"][:, sel].astype("f")


def build(group):
    z = observations(group)
    months = list(periods(group))
    past = []
    rolled = []
    ids = []
    centers = []
    i = 0
    for month in months:
        file = store(group) / month / "recovery" / "observations.npz"
        with np.load(file) as f:
            n = len(f["t"])
            assert all(np.array_equal(f[k], z[k][i : i + n]) for k in ("t", "asset", "lower", "d"))
            var = f["observed"] ** 2
            forward = np.cumsum(var, axis=1)[:, 1:]
            forward[:, -1] -= var[:, 0]
            total = forward + f["known"]
            assert np.array_equal(total > 1, f["actual"])
            past.append(f["high"])
            rolled.append(np.sqrt(total))
            codes, profile = words(group, month, f)
            ids.append(codes)
            centers.append(profile)
            i += n
    assert len(z["d"]) == i
    xx = {k: z[k] for k in ("t", "asset", "d", "lower", *MODELS)}
    xx["ids"] = np.concatenate(ids)
    xx["profile"] = np.stack(centers)
    xx["past"] = np.concatenate(past).astype("f")
    xx["observed"] = np.concatenate(rolled).astype("f")
    # Save the flags separately; no thresholding of rounded screen values.
    xx["active"] = (np.concatenate(rolled) > 1).astype("u1")
    assert np.array_equal((xx["active"] * np.arange(1, 13)).max(1), z["d"])
    result = dict(
        n=i, assets=z["assets"].tolist(), months=months, columns={k: pack(v) for k, v in xx.items()}
    )
    loc = ROOT / "site" / "data" / "schedule" / (group + ".js")
    loc.parent.mkdir(parents=True, exist_ok=True)
    loc.write_text(
        f'globalThis.QData["schedule/{group}"]=' + json.dumps(result, separators=(",", ":")) + ";\n"
    )
    policy = lambda name: (z[name] > 384 * 0.2).sum(1)
    gap = abs(policy("gru_base") - policy("gru_word"))
    select = np.lexsort((z["asset"], z["t"], -gap.astype(int)))[0]
    print(
        group,
        i,
        loc.stat().st_size,
        select,
        z["assets"][z["asset"][select]],
        z["t"][select],
        "predicted times",
        policy("gru_base")[select] * 5,
        policy("gru_word")[select] * 5,
        flush=True,
    )


if __name__ == "__main__":
    for g in GROUPS:
        build(g)
