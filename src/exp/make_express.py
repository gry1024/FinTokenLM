import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from engine.market import CACHE,BASE,GATE,ROOT,utc,save
from engine.codec import *
from exp.frontier import robust
from engine.fields import examples
from threadpoolctl import threadpool_limits

def run():
    tag='a-stable'
    path=CACHE/'fields/dense_runs'
    z=np.load(path/(tag+'.npz'))['z'][:,:63315,:]
    ens=json.loads((path/(tag+'.json')).read_text())
    law=predicted_cdf(z)
    book=robust(law,256,w=.30,scale=1.)
    print('book length',len(book['table']),flush=True)
    parts=[];codes=[];val=[]
    for s in BASE:
        x,t,y,u,names,_=examples(s,step=300)
        mask=(t>=utc('2026-11-05'))
        ids,_,a=predict(book,ens,x[mask],names)
        parts.append(a);codes.append(ids.astype('u1'));val.append(y[mask,0])
        print(s,len(ids),flush=True)
    save(CACHE/"fields/analog_express.npz",t=t[mask],assets=np.array(BASE),probs=np.stack(parts,1),ids=np.stack(codes,1),
         book=np.asarray(book["table"]),levels=GRID*GATE,y=np.stack(val,1))
if __name__=="__main__":
    with threadpool_limits(2):run()

