"""Export five-minute evidence for exactly the cases identified by the protocol."""
from datetime import datetime,timezone
from pathlib import Path
import json,argparse
from run import HERE, FIELD
from shift.source import panel,inputs,GATE
import numpy as np


def trace(kind,sym,t):
    month=datetime.fromtimestamp(t,timezone.utc).strftime("%Y-%m")
    b,stamp,u=(inputs(month,"client",sym) if kind=="client" else panel.retrieve(kind,sym,month)[0])
    k=int(np.searchsorted(stamp,t))
    start=max(0,k-23)
    end=min(len(stamp),k+14)
    if k<23 or stamp[k]!=t or np.any(np.diff(stamp[start:end])!=300):
        raise ValueError("missing origin or five-minute history")
    cap=float(u[0]*GATE)
    rv=b[start:end,11].astype(float)
    rolling=np.sqrt(np.convolve(rv**2,np.ones(12),mode="valid"))/cap
    x=b[start+11:end]
    rows=[[round(float(r),5),round(float(v),8),int(n),round(float(q),2),round(float(a),8)]
          for r,v,n,q,a in zip(x[:,0],x[:,11],x[:,4],x[:,5],rolling)]
    return dict(market=sym,t=t,gate_bp=cap,history=[round(z,8) for z in rv[:11]],rows=rows)


def export(folder):
    d=json.loads((folder/"desk.json").read_text())
    cases=[]
    for c in d["cases"]:
        selected={(c["market"],c["origin"]):["event"]}
        for model,a in c["models"].items():
            if a["market"]:
                selected.setdefault((a["market"],a["issue"]),[]).append(model)
        paths=[dict(by=names,**trace(d["sample"],*key)) for key,names in selected.items()]
        event=paths[0]["rows"]
        lead=next((j-12)*5 for j,r in enumerate(event) if j>12 and r[-1]>1)
        if len(event)!=26 or abs(event[-1][-1]-c["ratio"])>2e-6 or lead!=c["lead"]:
            raise ValueError("event trace does not settle the selected case")
        cases.append(dict(tag=c["tag"],team=c["team"],start=c["start"],paths=paths))
    payload=dict(sample=d["sample"],minutes=list(range(-60,66,5)),
                 fields=["r_bp","rv_bp","trades","usdt","hour_to_gate"],cases=cases)
    (folder/"paths.json").write_text(json.dumps(payload,allow_nan=False,
                separators=(",",":"))+"\n")
    print(f'{len(cases)} cases, {sum(len(c["paths"]) for c in cases)} five-minute traces')


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    export(cli.parse_args().folder)
