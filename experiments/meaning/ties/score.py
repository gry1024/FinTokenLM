"""Re-score fixed readers on old labels, true closing prices and integer counts.

Usage from the field directory: python -B meaning/ties/score.py
Only NumPy, the shipped tests, their training sufficient statistics, and these
sparse patches are needed. Does not import market-data or training scripts.
"""
from pathlib import Path
import csv
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from proof.read import Calendar, holm, load, test
from meaning.read import DATA, FAMILIES, GROUPS, READERS, TESTS, losses, reader
from meaning.portable import table
from meaning.ties.build import CORPUS, CUTS, WINDOWS, corpus

STAGES = ("original", "price", "price_count", "also_double")
QUESTIONS = ("body1>0", "body3>0", "body12>0")
METRICS = ("all", *FAMILIES, *QUESTIONS)
SINGLE = "W5/shape5"
PAIRS = (SINGLE, *TESTS)


def apply(group, t, asset, labels, stage="price_count"):
    """Return a corrected copy. Columns are zero-based, including the corpus's six bits."""
    if stage not in STAGES:
        raise ValueError(stage)
    result = labels.copy()
    if stage == "original":
        return result
    with np.load(HERE / f"{group}.npz") as z:
        assert len(t) == len(asset) == len(labels) == int(z["n"])
        for prefix in ("", "alt_") if stage == "also_double" else ("",):
            def read(key):
                return z[prefix+key]

            row, col = read("row"), read("col")
            np.testing.assert_array_equal(t[row], read("t"))
            np.testing.assert_array_equal(asset[row], read("asset"))
            np.testing.assert_array_equal(labels[row,col], read("old"))
            np.testing.assert_array_equal(read("left") > read("right"), read("new"))
            assert np.all(read("old") != read("new"))
            field = CORPUS[col] if group == "corpus" else col
            if not prefix:
                price = field % 22 == 14
                # Verify the equality of observed end prices, and rebuild both integer products.
                assert np.all(read("left")[price] == read("right")[price])
                k = np.array([i for i,_ in WINDOWS])[field[~price]//22]
                h = CUTS[field[~price]%22-8]
                base = 6*k*z["twice"][~price]
                np.testing.assert_array_equal(100*(60*z["after"][~price]+base), read("left")[~price])
                np.testing.assert_array_equal(h*(5*k*z["before"][~price]+base), read("right")[~price])
                assert np.all(read("left")[~price] == read("right")[~price])
            take = field%22 == 14 if stage=="price" else np.ones(len(row), bool)
            result[row[take], col[take]] = read("new")[take]
    return result


def answers(d, packet, release):
    """The two single codes use the published table precision; packet tests use the original reader."""
    for k,j in (("W5",3), ("shape5",4)):
        tab = table(d, j)
        if release and k == "W5":
            external = np.fromfile(HERE.parent/"W.u16", "<u2").reshape(32, 66)
            np.testing.assert_array_equal(tab, external)
            tab = external
        yield k, tab[packet[:,j]].astype("d")/10000
    for k, fields in READERS.items():
        if k not in ("mean","alone") and max(fields)<packet.shape[1]:
            yield k, reader(d, packet, fields)


def score(group):
    release = group == "blind"
    meta, z = load(group)
    clock = Calendar(meta,z,168)
    n = meta["n"]
    with np.load(DATA/("december.npz" if release else group+".npz")) as d:
        packet = d["codes"]
        truth = np.unpackbits(d["labels"], count=66, axis=1)
        t, asset = d["t"], d["asset"]
        assert np.array_equal(t,z["t"]) and np.array_equal(asset,z["asset"])
    targets = [apply(group,t,asset,truth,s) for s in STAGES]
    old = json.loads((HERE.parent/"portable.json").read_text())["panels"][group]
    months = t.astype("datetime64[s]").astype("datetime64[M]")
    # Pair the UTC hours. Preserve the three sign questions separately from the
    # two whole signed families (whose outer thresholds also test magnitude).
    per_hour, sums = {}, {}
    signed = {k:np.zeros((4,clock.shape[0])) for k in SINGLE.split("/")}
    for month in meta["months"]:
        with np.load(DATA / ("fit-december.npz" if release else month+".npz")) as f:
            d = dict(f)
        rows = np.arange(n) if release else np.flatnonzero(months == np.datetime64(month))
        assert d["end"]<=t[rows].min()
        assert list(d["labels"][14::22]) == list(QUESTIONS)
        y = [a[rows] for a in targets]
        for key,p in answers(d,packet[rows],release):
            if key not in sums:
                sums[key] = np.zeros((len(STAGES), len(METRICS)))
                per_hour[key] = np.zeros((len(STAGES), clock.shape[0]))
            for j,a in enumerate(y):
                block = losses(p,a).astype("f")
                rowscore = block.mean((1,2),dtype="d")
                ups = (p[:,14::22]-a[:,14::22])**2
                sums[key][j] += np.r_[rowscore.sum(),block.mean(1,dtype="d").sum(0),ups.sum(0)]
                per_hour[key][j] += np.bincount(clock.row[rows],rowscore,minlength=clock.shape[0])
                if key in signed and STAGES[j]=="price_count":
                    joint = block[:,:,2:4].mean((1,2),dtype="d")
                    for k,col in enumerate([joint,*ups.T]):
                        signed[key][k] += np.bincount(clock.row[rows],col,minlength=clock.shape[0])
    time_count = clock.resample(np.bincount(clock.row,minlength=clock.shape[0]))
    paired = []
    for pair in PAIRS:
        a,b = pair.split("/")
        if a not in per_hour or b not in per_hour:
            continue
        for j,stage in enumerate(STAGES):
            diff, ref = per_hour[b][j]-per_hour[a][j], per_hour[b][j]
            sampled = clock.resample(diff)
            lower,upper = np.quantile(100*sampled/clock.resample(ref),[.025,.975])
            _,p = test(sampled/time_count,diff.sum()/n)
            gain = 100*diff.sum()/ref.sum()
            if pair==SINGLE and stage=="original":
                np.testing.assert_allclose(gain,old["pairs"]["alone/past"]["percent"],atol=1.e-8)
            paired.append(dict(group=group,stage=stage,pair=pair,rows=n,
                               gain_pct=gain,low=lower,high=upper,p=p))
    scores = []
    for j,stage in enumerate(STAGES):
        for k,task in enumerate(METRICS):
            ls = {key:v[j,k]/n for key,v in sums.items()}
            scores.append(dict(
                group=group,stage=stage,task=task,rows=n,
                positive=int(targets[j][:,14+22*(k-6)].sum()) if k>=6 else "",
                **ls, W5_gain=100*(1-ls["W5"]/ls["shape5"]),
                IPDW_gain=100*(1-ls["word"]/ls["shape"]),
            ))
    contrasts = []
    for j,task in enumerate(("body_flow", *QUESTIONS)):
        x, ref = signed["W5"][j], signed["shape5"][j]
        draws = 100*clock.resample(ref-x)/clock.resample(ref)
        lo,hi = np.quantile(draws, [.025,.975])
        contrasts.append(dict(group=group,stage="price_count",task=task,rows=n,
                              W5=x.sum()/n,shape5=ref.sum()/n,
                              gain_pct=100*(1-x.sum()/ref.sum()),low=lo,high=hi))
    return scores,paired,contrasts


def write(name, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (HERE/name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    paired, metrics, counts, tests, signed = [], [], [], [], []
    with np.load(DATA/"fit-december.npz") as d:
        names = d["labels"].tolist()
    for g in (*GROUPS, "blind", "corpus"):
        if g == "corpus":
            assets, t, a, original = corpus()
            fixed = apply(g,t,a,original)
            print(g, "direction and count edits", (original!=fixed).sum(0))
        else:
            s,p,c = score(g)
            metrics.extend(s)
            paired.extend(p)
            signed.extend(c)
            print(g,"W5 / shape5 %",*(round(r["gain_pct"],5) for r in p if r["pair"]==SINGLE))
        with np.load(HERE/f"{g}.npz") as f:
            for j,name in enumerate(names):
                if g=="corpus" and j not in CORPUS:
                    continue
                if j%22 not in range(8,13) and j%22!=14 and not f["double_diff"][j]:
                    continue
                counts.append(dict(group=g,question=name,rows=int(f["n"]),
                    ties=f["tied"][j],edits=f["changed"][j],
                    zero_trades=f["no_trades"][j] if j%22==14 else "",
                    double_only=f["double_diff"][j]))
    for stage in STAGES:
        test_rows = [[r for r in paired if r["stage"]==stage and r["group"] in GROUPS and r["pair"]==q]
                     for q in TESTS]
        assert all(len(v)==len(GROUPS) for v in test_rows)
        worst = [max(r["p"] for r in rows) for rows in test_rows]
        for q,rows,p,adj in zip(TESTS,test_rows,worst,holm(worst)):
            tests.append(dict(stage=stage,pair=q,worst_p=p,holm=adj,
                              holds=adj<.05 and min(r["low"] for r in rows)>0))
    write("edits.csv",counts)
    write("scores.csv",metrics)
    write("paired.csv",paired)
    write("signed.csv",signed)
    write("six.csv",tests)


if __name__ == "__main__":
    main()
