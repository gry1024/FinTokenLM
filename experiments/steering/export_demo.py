"""Extract two deterministic retrospective rows. This exporter alone reads historical blocks."""

from transfer import calculate, PERIODS, NAMES, load_spec
from data import RESULTS, HERE, BASE, raw, settle, visible, CACHE
from report import load, draws
from engine.market import GATE, iso
from receive import unpack
import json
import numpy as np


def truth(feed, t):
    y = float(settle(feed, np.array([t]))[0])
    gate = float(feed[2][0] * GATE)
    b, stamp, _ = feed
    j = np.searchsorted(stamp, t)
    assert stamp[j + 13] == t + 3900
    future = b[j + 2 : j + 14, 11].astype(float)
    rv = float(np.linalg.norm(future))
    assert abs(rv / gate - y) < 2e-5 and (rv > gate) == (y > 1)
    return dict(rv=rv, gate=gate, blocks=future.tolist())


def export():
    root = RESULTS / "modern"
    out = []
    for record in json.loads((RESULTS / "examples.json").read_text()):
        if record["group"] != "cohort":
            continue
        t = record["origin"]
        m = record["utc"][:7]
        with np.load(root / "wire" / f"{m}.npz") as z, np.load(root / "fixed" / f"{m}.npz") as f:
            i = np.searchsorted(z["t"], t)
            ids = unpack(z["frames"][[i]])[0]
            assert ids.tolist() == record["codes"]
            items = []
            for j, name in enumerate(BASE):
                a = truth(raw(name, "client", m, True), t)
                r = int(z["R"][i, j])
                assert (a["rv"] > a["gate"]) == bool(z["actual"][i, j])
                alternatives = {}
                for tag in ("D5", "W", "Grid"):
                    q = int(unpack(f[tag + "_frames"][[i]])[0, j])
                    alternatives[tag] = float(f[tag + "_local"][r, q])
                items.append(dict(symbol=name, R=r, **a, **alternatives))
            target = record["receiver"]
            r = truth(visible("cohort", m, target)[0], t)
            assert (r["rv"] > r["gate"]) == record["remote"]["event"]
            table = z["local_J32"]
            eta = z["cross_lookup"]
            origin = dict(
                utc=iso(t),
                start=iso(t + 300),
                stop=iso(t + 3900),
                focus=record["index"],
                senders=items,
                hex=z["frames"][i].tobytes().hex(),
                base=f["base"].tolist(),
                table=table.tolist(),
                score=eta.tolist(),
                direction=z["observed_J32"].tolist(),
                receiver=dict(
                    symbol=target,
                    **r,
                    x=record["remote"]["none"],
                    W=record["remote"]["W"],
                    D5=record["remote"]["D5"],
                    Grid=record["remote"]["Grid"],
                    local=record["discount"],
                    rate=record["rate"],
                ),
                checks=dict(source=record["local"]["J32"], remote=record["remote"]["J32"]),
            )
            out.append(origin)
    (HERE / "classroom" / "ticks.js").write_text(
        "const TICKS = " + json.dumps(out, allow_nan=False, separators=(",", ":")) + ";\n"
    )


def annual():
    """Same-year paired decisions. Keep both directions of every changed call."""
    panels = {"sender": [], "cross": []}
    for m in PERIODS:
        w, f = load_spec(m)
        frame = unpack(w["frames"])
        r = w["R"]
        own = dict(none=f["base"][r], J32=w["local_J32"][r, frame])
        for key in ("W", "D5", "Grid"):
            own[key] = f[key + "_local"][r, unpack(f[key + "_frames"])]
        panels["sender"].append(
            (
                w["actual"].ravel(),
                np.column_stack([own[k].ravel() for k in NAMES]),
                w["t"],
                np.full(len(r), r.shape[1], dtype="i8"),
            )
        )
        a = calculate(CACHE / "cohort", m)
        ok = np.isfinite(a["y"])
        panels["cross"].append((a["y"][ok].astype(bool), a["cross"][ok], a["t"], ok.sum(1)))
    rows = load(RESULTS / "scores.csv")
    output = {}
    for role, items in panels.items():
        group = "modern" if role == "sender" else "cohort"
        y, p, clock, count = map(np.concatenate, zip(*items))
        assert count.sum() == len(y)
        buckets = np.repeat(np.arange(len(clock)), count)
        result = {k: dict(brier=float(np.mean((y - p[:, i]) ** 2))) for i, k in enumerate(NAMES)}
        # Every UTC tick including partially absent panels gets a single common resampling weight.
        # These pointwise intervals describe sensitivity, without searching for the best cutoff.
        for ix, k in enumerate(NAMES):
            m = result[k]["intervals"] = {}

            old = next(r for r in rows if (r["group"], r["reader"], r["key"]) == (group, role, k))
            assert abs(float(old["brier"]) - result[k]["brier"]) < 1e-11
            for h in range(5, 41):
                a = p[:, ix] >= h / 100
                b = p[:, -1] >= h / 100
                counts = [
                    int((a & y).sum()),
                    int((a & ~y).sum()),
                    int((b & ~a & y).sum()),
                    int((~b & a & y).sum()),
                    int((b & ~a & ~y).sum()),
                    int((~b & a & ~y).sum()),
                ]
                if h in (10, 20):
                    assert counts[:2] == [int(old[x + str(h)]) for x in ("tp", "fp")]
                result[k][h] = counts
                if k != "J32":
                    change = b.astype("i1") - a.astype("i1")
                    total = np.column_stack(
                        [
                            np.bincount(buckets, weights=change * part, minlength=len(count))
                            for part in (y, ~y)
                        ]
                    )
                    np.testing.assert_array_equal(
                        total.sum(0), [counts[2] - counts[3], counts[4] - counts[5]]
                    )
                    sim = draws(clock, count, total) * len(y)
                    m[h] = np.quantile(sim, [0.025, 0.975], axis=0).T.round(2).tolist()
        output[role] = dict(n=len(y), events=int(y.sum()), groups=result)
        print(role, len(y), result["none"][20], result["J32"][20], result["none"]["intervals"][20])
    (HERE / "classroom" / "year.js").write_text(
        "const YEAR = " + json.dumps(output, allow_nan=False, separators=(",", ":")) + ";\n"
    )


if __name__ == "__main__":
    export()
    annual()
