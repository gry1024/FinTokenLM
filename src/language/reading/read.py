"""Recompute the paired scores from the packed ranks, hourly totals and proof columns."""
from pathlib import Path
import json, os, sys
sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None

import numpy as np
from language.reading import ranks
from proof.read import load, Calendar

GROUPS = ("cohort","early")
ARMS = ("ar","base","direct")
NAMES = tuple(a+s for a in ARMS for s in ("","_adj"))


def panel(group):
    meta,c = load(group)
    cut = np.array(meta["months"][5:7], dtype="datetime64[M]").astype("datetime64[s]").astype("i8")
    i,j = np.searchsorted(c["t"],cut)
    cols = {k:c[k][i:].astype("d" if k in ("y","previous") else "i8")
            for k in ("t","y","previous","asset")}
    cols["high"] = cols["previous"]>1
    probs = np.column_stack([c[k][i:] for k in ("ar_p__word","ar_p__base","p__word")])
    return cols, probs.astype("d"), int(j-i), meta


def compare(cal,a,b):
    """a against b, using totals per hour. Paired weekly circular resampling."""
    d = b-a
    lo,hi = np.quantile(100*cal.resample(d)/cal.resample(b),[.025,.975])
    return dict(gain=100*d.sum()/b.sum(),lo=lo,hi=hi)


def check(cal,truth,k,flags,high,bands,direct):
    """k holds three counts of 128. All masks below are post-hoc diagnostics."""
    p = k.astype("d")/128.
    mc = (p*(1-p)/127).sum(1)/9
    finite = ((truth-p.mean(1))**2).mean()
    gap = finite-((truth-direct)**2).mean()
    # For each seed reserve a uniformly chosen path. Remaining 127 have zero
    # hits with probability 1 if k=0, 1/128 if k=1, 0 otherwise. Conditional
    # on all 381 being quiet, the three held-out indicators sum to sum(k).
    z = np.prod(np.where(k==0,1.,np.where(k==1,1./128,0.)),axis=1)
    actual = truth*z
    held = k.sum(1)*z/3.
    hourly = lambda v: np.bincount(cal.row,weights=v,minlength=len(cal.hours))
    ratio = cal.resample(hourly(actual))/cal.resample(hourly(held))
    by_market = lambda v: np.bincount(cal.asset,weights=v,minlength=cal.shape[1])
    omit = (actual.sum()-by_market(actual))/(held.sum()-by_market(held))
    monthly = [hourly(actual)[m].sum()/hourly(held)[m].sum()
               for m in (cal.month==date for date in np.unique(cal.month))]
    z0 = k.sum(1)==0
    blind = z0 & truth
    beyond = (flags&1)>0
    floor_hit = (flags&2)>0
    impossible = (flags&4)>0
    above_all = (flags&8)>0
    jump = (flags&16)>0
    above95 = (flags&32)>0
    cap = (flags&64)>0
    upper = (bands&2)>0
    def cases(sel, robust):
        return dict(n=int(sel.sum()),quiet=int((sel&~high).sum()),concentrated=int((sel&jump).sum()),
                    above_even_at_min=int((sel&robust).sum()),reaches_I47=int((sel&cap).sum()),
                    direct_hits=int((sel&(direct>=.2)).sum()),direct_sum=direct[sel].sum())
    return dict(brier=finite,mc=mc.mean(),mc_pct=100*mc.mean()/finite,
                mc_pct_of_gap=100*mc.mean()/gap if gap>0 else None,
                infinite=finite-mc.mean(),seeds_mean=p.mean(0).tolist(),
                no_hits=int(z0.sum()),no_hits_direct=direct[z0].sum(),
                masked_381=dict(mass=z.sum(),actual=actual.sum(),model=held.sum(),monthly=monthly,
                                omit_one_market=[omit.min(),omit.max()],
                                ratio=actual.sum()/held.sum(),ci=np.quantile(ratio,[.025,.975]).tolist()),
                zero_but_event=cases(blind,floor_hit),
                beyond_max=cases(beyond,above_all),
                above95=cases(upper,above95),
                threshold=dict(n=int(truth.sum()),impossible=int((truth&impossible).sum()),
                               unavoidable=int((truth&floor_hit).sum()),
                               zero_impossible=int((blind&impossible).sum())))


def replay(group):
    cols,probs,start,meta = panel(group)
    with np.load(HERE/(group+".npz")) as f:
        ranks_h,seed,flags,miss,total = (f[k] for k in ("ranks","seed","flags","miss","total"))
    t,asset,active = (cols[k] for k in ("t","asset","high"))
    p = []
    for i in range(len(ARMS)):
        original = probs[:,i]
        calibrated,_ = ranks.walk(t,asset,active,ranks_h[i],original,start)
        p.extend([original[start:],calibrated])
    start_data = {k:v[start:] for k,v in cols.items()}
    truth = start_data["y"]>1.
    hi = start_data["high"]
    cal = Calendar(dict(hours=len(np.unique(t[start:])),assets=meta["assets"]),start_data,168)
    # total[model, state, term, UTC hour] contains interval width and
    # 20 times the distance outside each boundary, summed across markets.
    out = {}
    for key,sel in (("all",np.ones(len(hi),bool)),("normal",~hi),("active",hi)):
        part = total.sum(1,dtype="d") if key=="all" else total[:,int(key=="active")].astype("d")
        n = int(sel.sum())
        score = part.sum(1)
        y = truth[sel]
        res = out[key] = dict(n=n,events=int(y.sum()),mean=start_data["y"][sel].mean(),methods={},interval={},brier={})
        hourly = []
        for j,name in enumerate(NAMES):
            a = p[j][sel]
            marks = miss[j,sel]
            wit,bot,top = part[j].sum(1)/n
            brier = (a-y)**2
            hourly.append(np.bincount(cal.row[sel],weights=brier,minlength=len(cal.hours)))
            res["methods"][name] = dict(
                cover=np.mean((marks&3)==0),below=np.mean((marks&1)>0),above=np.mean((marks&2)>0),
                above90=np.mean((marks&4)>0),width=wit,low_cost=bot,high_cost=top,
                score=score[j].sum()/n,brier=brier.mean(),p=a.mean(),
                reviews=int((a>=.20).sum()),hits=int(((a>=.20)&y).sum()))
        for i,j in ((1,0),(3,2),(5,4),(0,2),(1,3),(0,4),(1,5)):
            pair = NAMES[i]+"/"+NAMES[j]
            res["interval"][pair] = compare(cal,score[i],score[j])
            res["brier"][pair] = compare(cal,hourly[i],hourly[j])
    out["diagnosis"] = check(cal,truth,seed,flags,hi,miss[0],p[4])
    return out


def main():
    result = {g:replay(g) for g in GROUPS}
    from language.reading.live import settle
    result["live"] = settle()
    text = json.dumps(result,ensure_ascii=False,indent=1,allow_nan=False)
    if "--emit" in sys.argv:
        (HERE/"summary.json").write_text(text+"\n",encoding="utf8")
    if "--json" in sys.argv:
        print(text)
        return
    for g in GROUPS:
        d = result[g]
        print(f"\n{g}  {d['all']['n']:,} 个市场小时")
        print("读法             终点覆盖  低于下界  高于上界   平均宽度   区间分数     Brier")
        for name,row in d["all"]["methods"].items():
            print(f"{name:14s}{row['cover']:8.2%}{row['below']:10.2%}{row['above']:10.2%}"
                  f"{row['width']:10.4f}{row['score']:11.4f}{row['brier']:11.6f}")
        q = d["all"]["interval"]["ar_adj/ar"]
        print(f"逐词续写校准后，区间分数降低 {q['gain']:.2f}%  [{q['lo']:.2f}, {q['hi']:.2f}]")
        q = d["diagnosis"]
        print(f"384 条全未越线 {q['no_hits']:,} 次，随后发生 {q['zero_but_event']['n']} 次。"
              f"有限抽样占 Brier 约 {q['mc_pct']:.2f}%。")
        r = q["masked_381"]
        print(f"381 条全未越线，实测 {r['actual']:.2f} 次，留出情景预期 {r['model']:.2f} 次，"
              f"相差 {r['ratio']:.2f} 倍。")
    f = result["live"]["word"]
    print(f"\n现场 {f['n']} 条，终点在带内 {f['endpoint']} 条，全程 12 个检查点都在带内 {f['through']} 条。")


if __name__=="__main__":
    main()

