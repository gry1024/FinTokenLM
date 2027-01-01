"""Recompute the paired tests from saved market-hours. Only NumPy is required."""
import argparse
import base64
import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
GROUPS = ("client", "cohort", "early", "blind")
MAIN = ("cohort", "early")
FAMILIES = {
    "same_input": (("A","v1","word/base"), ("B","v1","raw_word/raw"),
                   ("C","equal","M+D/M"), ("D","equal","F+O/F")),
    "quantized": (("Cq","equal","M+D/M+d"), ("Dq","equal","F+O/F+o")),
}
SAME = ("vol","risk","ratio")
REPS = 6000


def load(group, folder=HERE/"data"):
    """Read only data/<group>.js as JSON. No JS evaluation and no summary tables."""
    file = Path(folder)/(group+".js")
    text = file.read_text(encoding="utf8").strip()
    prefix = 'globalThis.QData["observations/'+group+'"]='
    if not (text.startswith(prefix) and text.endswith(";")):
        raise ValueError(f"{file}: wrong format")
    meta = json.loads(text[len(prefix):-1])
    del text
    arrays = {}
    for name,col in meta.pop("columns").items():
        dtype = np.dtype(col["dtype"]).newbyteorder("<")
        raw = gzip.decompress(base64.b64decode(col["bytes"], validate=True))
        values = np.frombuffer(raw, dtype=dtype)
        if len(values)!=meta["n"] or not np.isfinite(values).all():
            raise ValueError(f"{file}: incomplete {name}")
        arrays[name] = values
    t,a = arrays["t"].astype("i8"),arrays["asset"]
    if a.max()>=len(meta["assets"]) or np.any(np.diff(t*256+a)<=0) or np.any(t%3600):
        raise ValueError(f"{file}: invalid timestamp or duplicate asset-hour")
    return meta,arrays


def export(path,meta,c,asset=None,sample=None,seed=748):
    selected = np.arange(meta["n"])
    if asset:
        selected = np.flatnonzero(c["asset"]==meta["assets"].index(asset))
    if sample is not None:
        if not 0<sample<=len(selected):
            raise ValueError(f"sample must be between 1 and {len(selected)}")
        selected = np.sort(np.random.default_rng(seed).choice(selected, sample, replace=False))
    with Path(path).open("w",encoding="utf8",newline="") as stream:
        out = csv.writer(stream)
        out.writerow(["market","origin_utc","event","high",*c])
        for i in selected:
            dt = datetime.fromtimestamp(int(c["t"][i]),timezone.utc)
            out.writerow([meta["assets"][int(c["asset"][i])],dt.isoformat(),int(c["y"][i]>1),
                          int(c["previous"][i]>1), *(v[i].item() for v in c.values())])
    print(f"{path}   {len(selected):,} rows",file=sys.stderr)


def holm(p):
    # Sorted step-down familywise adjustment. The order of the arguments is retained.
    adjusted = [0.]*len(p)
    last = 0.
    for j,i in enumerate(sorted(range(len(p)),key=p.__getitem__)):
        last = min(1., max(last, (len(p)-j)*p[i]))
        adjusted[i] = last
    return adjusted


def test(draw,observed):
    good = draw[np.isfinite(draw)]
    lo,hi = np.quantile(good,[.025,.975])
    p = (1+int((np.abs(good-observed)>=abs(observed)).sum()))/(len(good)+1)
    return [float(lo),float(hi)],p


class Calendar:
    """Keep all assets together, inserting empty hours across month boundaries."""
    def __init__(self,meta,c,block):
        times = c["t"].astype("i8")
        stamps,self.row = np.unique(times,return_inverse=True)
        self.asset = c["asset"]
        self.hours = (stamps-stamps[0])//3600
        self.shape = (len(stamps),len(meta["assets"]))
        self.n = int(self.hours[-1])+1
        self.month = stamps.astype("datetime64[s]").astype("datetime64[M]")
        self.block = block
        if self.n <= block or len(stamps)!=meta["hours"]:
            raise ValueError("inconsistent calendar")
        self.draw = np.random.default_rng(22017+block).integers(
            self.n,size=(REPS,(self.n+block-1)//block),dtype=np.int32)
        self.high = c["previous"]>1

    def total(self,values):
        array = np.zeros(self.shape)
        array[self.row,self.asset] = values
        return array

    def resample(self,hourly):
        # Circular blocks with the final excess removed, along a regular clock.
        x = np.zeros(self.n)
        x[self.hours] = hourly
        prefix = np.r_[0.,np.cumsum(np.r_[x,x[:self.block]])]
        a = self.draw
        total = (prefix[a+self.block]-prefix[a]).sum(1)
        excess = self.block*a.shape[1]-self.n
        if excess:
            end = a[:,-1]+self.block
            total -= prefix[end]-prefix[end-excess]
        return total

    def paired(self,loss,ref,mask=None):
        if mask is None:
            mask = np.ones(len(loss),bool)
        x,y = (self.total(np.where(mask,v,0.)) for v in (loss,ref))
        n = int(mask.sum())
        w = self.total(mask)
        h = y.sum(1)
        delta = h-x.sum(1)
        average = float(delta.sum()/n)
        diff = self.resample(delta)
        count = self.resample(w.sum(1))
        means = diff[count>0]/count[count>0]
        ci,p = test(means,average)
        denom = self.resample(h)
        valid = (count>0)&(denom>1.e-14)
        ratio = np.quantile(100*diff[valid]/denom[valid],[.025,.975]).tolist() if valid.any() else None
        num = delta.sum()-(y-x).sum(0)
        den = h.sum()-y.sum(0)
        omit = (num[den>1.e-14]*100/den[den>1.e-14]).tolist()
        def gain(a,b):
            value = float(b.sum())
            return 100*(1-float(a.sum())/value) if value>1.e-14 else None
        return dict(n=n,model=float(x.sum()/n),reference=float(y.sum()/n),
                    wins=int(((y-x).sum(0)>0).sum()),assets=int(w.any(0).sum()),
                    absolute=average,percent=float(delta.sum()*100/h.sum()) if h.sum()>1.e-14 else None,
                    loo=[min(omit),max(omit)] if omit else None,
                    monthly=[gain(x[self.month==m],y[self.month==m]) for m in np.unique(self.month)],
                    blocks={str(self.block):dict(p=p,percent=ratio,absolute=ci)})

    def interaction(self,word,base):
        # Both strata use exactly the same origins in each simulated week.
        d = base.astype(float)-word.astype(float)
        effect = float(d[self.high].mean()-d[~self.high].mean())
        def means(mask):
            count = self.resample(self.total(mask).sum(1))
            sums = self.resample(self.total(d*mask).sum(1))
            return np.divide(sums,count,out=np.full(REPS,np.nan),where=count>0)
        ci,p = test(means(self.high)-means(~self.high),effect)
        return dict(effect=effect,ci=ci,p=p)


def actions(c,clock):
    """Twenty percent threshold, paid checks and one half avoidable out of ten."""
    yes = c["y"]>1
    alerts = {k:c["p__"+k].astype(float)>=.2 for k in ("word","base","raw","raw_word","shape","soft","candle")}
    models,pairs = {},{}
    for name,a in alerts.items():
        tp,fp,miss = int((a&yes).sum()),int((a&~yes).sum()),int((~a&yes).sum())
        models[name] = dict(checks=int(a.sum()),hits=tp,fp=fp,misses=miss,cost=6*tp+fp+10*miss)
    for model,ref in [("word",k) for k in ("base","raw","shape","soft","candle")]+[("raw_word","raw")]:
        a,b = alerts[model],alerts[ref]
        add,lost = a&~b,b&~a
        change = (a.astype(int)-b)*(5*yes-1)
        benefit = clock.paired(np.zeros(len(yes)),change)
        ci = benefit["blocks"][str(clock.block)]["absolute"]
        pairs[model+"/"+ref] = dict(add_hits=int((add&yes).sum()),lose_hits=int((lost&yes).sum()),
            add_false=int((add&~yes).sum()),save_false=int((lost&~yes).sum()),extra=int(a.sum()-b.sum()),
            benefit=int(change.sum()),per1000=benefit["absolute"]*1000,per1000_ci=[x*1000 for x in ci])
    return dict(rule=.2,miss=10,fraction=.5,models=models,pairs=pairs)


def summarize(meta,c,block):
    clock = Calendar(meta,c,block)
    group = meta["group"]
    outcome = c["y"]>1.
    facts = dict(group=group,hours=meta["hours"],n=len(outcome),events=int(outcome.sum()),
                 high=int(clock.high.sum()),assets=meta["assets"],months=meta["months"])
    out = {k:dict(**facts,pairs={}) for k in ("v1","same","ar")}
    if group in MAIN:
        out["equal"] = dict(**facts,pairs={})

    def compare(task,names,metric="brier",state=""):
        def score(name):
            if metric=="brier":
                key = "ar_p__" if task=="ar" else "p__"
                return (c[key+name].astype(float)-outcome)**2
            return c[metric+"__"+name].astype(float)
        a,b = names.split("/")
        mask = {"":None,"high:":clock.high,"normal:":~clock.high}[state]
        row = clock.paired(score(a),score(b),mask)
        out[task]["pairs"][state+metric+":"+names] = row
        return row

    def adjust(rows):
        for item,adj in zip(rows,holm([r["blocks"][str(block)]["p"] for r in rows])):
            item["holm"] = adj

    adjust([compare("v1",pair) for pair in ("word/base","raw_word/raw")])
    for name in ("candle","raw","shape","soft"):
        compare("v1","word/"+name)
    compare("v1","word/base","ipd")
    for metric in ("brier","ipd"):
        adjust([compare("same","word/"+name,metric) for name in SAME])
    if group in MAIN:
        for family in FAMILIES.values():
            for _,task,names in family:
                if task=="equal":
                    compare(task,names)
    for state in ("","high:","normal:"):
        for metric in ("brier","vol_crps","tail"):
            r = compare("ar","word/base",metric,state)
            if metric=="brier":
                mask = {"":np.ones(len(outcome),bool),"high:":clock.high,"normal:":~clock.high}[state]
                aa,bb = [c["ar_p__"+arm].astype(float)[mask]>=.2 for arm in ("word","base")]
                seq = outcome[mask]
                delta = aa.astype(int)-bb
                r["decisions"] = dict(extra=int(delta.sum()),added=int((aa&~bb&seq).sum()),
                                      missed=int((bb&~aa&seq).sum()),saved=int((delta*(5*seq-1)).sum()))
    term = clock.interaction(c["vol_crps__word"],c["vol_crps__base"])
    high = out["ar"]["pairs"]["high:vol_crps:word/base"]
    high["holm"],term["holm"] = holm([high["blocks"][str(block)]["p"],term["p"]])
    out["ar"]["interaction"] = term
    out["actions"] = actions(c,clock)
    return out


def joint(data,block):
    out = {}
    for label,tests in FAMILIES.items():
        rows = []
        for name,task,contrast in tests:
            key = "brier:"+contrast
            groups = {}
            for g in MAIN:
                r = data[g][task]["pairs"][key]
                week = r["blocks"][str(block)]
                groups[g] = dict(n=r["n"],brier=r["model"],ref=r["reference"],gain=r["percent"],
                     ci=week["percent"],p=week["p"],wins=r["wins"],assets=r["assets"],
                     months=sum(x is not None and x>0 for x in r["monthly"]))
            rows.append(dict(id=name,task=task,contrast=key,groups=groups,
                             worst_p=max(r["p"] for r in groups.values())))
        for row,adj in zip(rows,holm([x["worst_p"] for x in rows])):
            groups = list(row["groups"].values())
            row["holm"] = adj
            row["supported"] = adj<.05 and min(r["ci"][0] for r in groups)>0
            row["reversed"] = adj<.05 and max(r["ci"][1] for r in groups)<0
        out[label] = rows
    return out


def check(data,combined,folder):
    """After recomputing, optionally compare every emitted field to the older reports."""
    count,worst,where = 0,0.,""
    def match(x,y,path):
        nonlocal count,worst,where
        if isinstance(x,dict):
            for k,v in x.items():
                match(v,y[k],path+"/"+k)
        elif isinstance(x,list):
            if len(x)!=len(y):
                raise ValueError(path+" wrong length")
            for j,(a,b) in enumerate(zip(x,y)):
                match(a,b,path+"/"+str(j))
        else:
            count+=1
            if x==y:
                return
            if isinstance(x,float) and isinstance(y,(int,float)):
                delta = abs(x-y)
                if delta>worst:
                    worst,where = delta,path
                if delta<=1.e-10:
                    return
            raise ValueError(f"{path}: {x} != {y}")
    for group,reports in data.items():
        for task,report in reports.items():
            actual = json.loads((folder/group/(task+".json")).read_text())
            match(report,actual,group+"/"+task)
    if combined:
        actual = json.loads((folder/"replication.json").read_text())
        match(combined,actual,"joint")
    print(f"核对 {count:,} 个字段，最大绝对差 {worst:.3g} {where}",file=sys.stderr)


def show(data,combined,block):
    print(f"连续 {block} 小时，同步循环抽块 {REPS:,} 次。降损列为正代表前者损失更低。")
    if combined:
        print("\n两次复验  配对降损 % [95%]          换市场 cohort                早一年 early       Holm p")
        for rows in combined.values():
            for r in rows:
                cols = [f"{v['gain']:+7.3f} [{v['ci'][0]:+7.3f},{v['ci'][1]:+7.3f}]" for v in r["groups"].values()]
                verdict = "改善" if r["supported"] else "变差" if r["reversed"] else "未通过"
                print(f"{r['id']:3} {r['contrast'][6:]:16}",*cols,f"{r['holm']:.5f}",verdict)
    for g,r in data.items():
        b = r["v1"]
        print(f"\n{g}   {b['n']:,} 市场小时，未来越线 {b['events']:,}，起报时已越线 {b['high']:,}")
        print("比较                         候选损失   对照损失    降低%    95%区间              胜出市场")
        for task in ("v1","same","ar"):
            for k,v in r[task]["pairs"].items():
                lo,hi = v["blocks"][str(block)]["percent"]
                print(f"{task+' '+k:31}{v['model']:.6f}   {v['reference']:.6f}  {v['percent']:+7.3f} "
                      f"[{lo:+7.3f},{hi:+7.3f}]    {v['wins']:2}/{v['assets']}")
        a = r["ar"]
        high = a["pairs"]["high:vol_crps:word/base"]
        term = a["interaction"]
        print(f"高波动 CRPS 校正 p={high['holm']:.6f}，与常态的绝对降损之差 {term['effect']:+.6f}，"
              f"区间 [{term['ci'][0]:+.6f},{term['ci'][1]:+.6f}]，校正 p={term['holm']:.6f}")
        m = r["actions"]["models"]
        print("直接头 20% 提醒，检查 / 命中  "+"    ".join(
            f"{k} {m[k]['checks']:,} / {m[k]['hits']:,}" for k in ("word","base","raw","candle")))
        print("改变方案                      净加检查  新命中  失去命中  新误报  省误报  检查等值净省")
        for k,v in r["actions"]["pairs"].items():
            print(f"{k:26} {v['extra']:+7} {v['add_hits']:7} {v['lose_hits']:9} {v['add_false']:7} "
                  f"{v['save_false']:7} {v['benefit']:+9}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",nargs="?",choices=GROUPS+("all",),default="all")
    parser.add_argument("--data",type=Path,default=HERE/"data")
    parser.add_argument("--block",type=int,choices=[24,72,168],default=168)
    parser.add_argument("--check",action="store_true",help="also compare against ../results/panels")
    parser.add_argument("--json",action="store_true",help="print full metrics as JSON")
    parser.add_argument("--csv",metavar="FILE",help="export records for one group instead of scoring")
    parser.add_argument("--asset",metavar="CODE",help="limit CSV to one asset")
    parser.add_argument("--sample",type=int,metavar="N",help="random CSV sample without replacement")
    parser.add_argument("--seed",type=int,default=748)
    args = parser.parse_args()
    if args.csv:
        if args.group=="all" or args.check or args.json:
            parser.error("CSV mode requires one group and no --check/--json")
        export(args.csv,*load(args.group,args.data),args.asset,args.sample,args.seed)
        return
    if args.asset or args.sample is not None:
        parser.error("--asset and --sample require --csv")
    if args.check and args.block!=168:
        parser.error("--check uses the pre-specified 168-hour block")
    groups = GROUPS if args.group=="all" else (args.group,)
    data = {g:summarize(*load(g,args.data),args.block) for g in groups}
    combined = joint(data,args.block) if args.group=="all" else {}
    if args.check:
        check(data,combined,HERE.parent/"results"/"panels")
    if args.json:
        print(json.dumps(dict(block=args.block,draws=REPS,joint=combined,data=data),allow_nan=False,indent=1))
    else:
        show(data,combined,args.block)


if __name__=="__main__":
    main()
