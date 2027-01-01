"""Daily sufficient statistics for the three registered comparisons, one asset at a time."""
from core import *
import gzip
from teacher import per_market

def score_rows(sym):
    x=per_market(sym)
    with np.load(SCRATCH/f"teacher_{sym}.npz") as f:
        # Seed × decision time. Hours are encoded with the prefix available at that query.
        pred={a:f[a][:,:,:12,:].reshape(3,-1,len(f["columns"]))[:,:NQ,:].astype(float) for a in ARMS}
    day=x["t"]//86400-DAY0
    fresh=(x["current_i"]>=32)&(x["previous_i"]<32)
    cases=[
      ("before", x["age32"]>=12, x["next_i"]>=32, pred["base"][:,:,0], pred["word"][:,:,0]),
      ("after",fresh,x["y"]>1,pred["base"][:,:,5],pred["word"][:,:,5]),
      ("refresh",fresh&(x["t"]>START),x["y"]>1,np.roll(pred["word"][:,:,5],1,axis=1),pred["word"][:,:,5]),
    ]
    for name,keep,label,control,test in cases:
        a=control.mean(0); b=test.mean(0)
        for d in range(DAYS):
            m=keep&(day==d)
            row=dict(case=name,market=sym,day=iso((d+DAY0)*86400)[:10],
                     n=m.sum(),events=label[m].sum())
            for z,f,allp in (("a",a,control),("b",b,test)):
                row[f"{z}_sum"]=float(f[m].sum())
                row[f"{z}_bs"]=float(((f[m]-label[m])**2).sum())
                row[f"{z}_flags"]=int((f[m]>=.1).sum())
                row[f"{z}_tp"]=int(((f[m]>=.1)&label[m]).sum())
                for seed,pr in zip(SEEDS,allp):
                    row[f"{z}_{seed}"]=float(((pr[m]-label[m])**2).sum())
            yield row

def main():
    with gzip.open(OUT/"daily.csv.gz","wt",newline="",encoding="utf-8") as f:
        writer=None
        for sym in SOURCE:
            for row in score_rows(sym):
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row.keys()))
                    writer.writeheader()
                writer.writerow(row)
    note("daily sums written")
if __name__=="__main__":
    main()
