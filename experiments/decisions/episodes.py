"""Settle an immutable ticket against first-onset labels from field.shift."""
from dataclasses import dataclass
import numpy as np
from .policy import ARMS,MODES,DAY,HOUR,WORK,BUFFER,Memory,dispatch

LIMIT=WORK+BUFFER


@dataclass(slots=True)
class Ticket:
    team:int
    start:int
    mode:str
    model:str
    issue:int
    market:str
    score:float | None
    reserve:float
    status:str
    ratio:float | None
    lead:int | None
    any_timely:int
    strong_timely:int
    full:int
    deadline:int
    available_now:int
    rankable:int
    rankable_strong:int
    top_before:int
    top_later:int


def result(data,idx,choice,team,start,mode,name,prior,tally):
    i=choice.slot
    h=idx[i]
    j=choice.market
    y=None
    lead=None
    if j<0:
        status="routine"
    elif not np.isfinite(data.y[h,j]):
        status="pending"
    else:
        y=float(data.y[h,j])
        if data.first[h,j]:
            lead=int(data.lead[h,j])
            status="timely" if lead>LIMIT else "late"
        elif y>1:
            status="repeat"
        else:
            status="false"
    n=0
    big=0
    for u,k in zip(*np.nonzero(data.first[idx])):
        a=idx[u]
        strong=data.y[a,k]>2.
        if data.lead[a,k]<=LIMIT:
            reason="deadline"
        else:
            n+=1
            big+=int(strong)
            if u>i:
                reason="routine_before" if j<0 else "spent"
            elif u<i:
                reason="waited"
            elif k==j:
                reason="hit"
            elif prior[k]>data.t[a]:
                reason="cooldown"
            else:
                reason="outranked"
        tally["all",reason]+=1
        if strong:
            tally["severe",reason]+=1
    # Post-hoc only. Holding the cooldown carried from the previous shift
    # fixed, at which times did the highest-scored market have a timely event?
    scores=data.prev[idx] if name=="prev" else data.p[name][idx]
    offered=data.calm[idx] & (data.t[idx,None]>=prior)
    timely=data.first[idx] & (data.lead[idx]>LIMIT)
    order=np.argsort(data.assets)
    mask=np.where(offered,scores,-np.inf)
    best=order[np.argmax(mask[:,order],axis=1)]
    spots=np.arange(len(idx)),best
    good=(offered & timely)[spots]
    strong=good & (data.y[idx][spots]>2.)
    return Ticket(team,start,mode,name,int(data.t[h]),str(data.assets[j]) if j>=0 else "",
                  choice.score,choice.bar,status,y,lead,n,big,int(data.full[h]),
                  int(i==len(idx)-1),int((timely[i]&offered[i]).any()),
                  int(good.any()),int(strong.any()),int(good[:i].any()),int(good[i+1:].any()))


def json_ticket(ticket,choice):
    return dict(issue=ticket.issue,market=ticket.market,status=ticket.status,ratio=ticket.ratio,
                lead=ticket.lead,steps=choice.steps if choice else [])


class Cases:
    def __init__(self):
        self.examples={}
        self.high=0.

    def visit(self,d,idx,team,start,tickets,trace):
        a,b=(tickets["reserve",k] for k in ("T-W","T-IPD"))
        label=None
        if (a.status=="timely")!=(b.status=="timely"):
            label="added" if a.status=="timely" else "lost"
        def sample(row,col,tag):
            key=idx[row]
            data=dict(tag=tag,team=team,start=start,origin=int(d.t[key]),market=str(d.assets[col]),
                ratio=float(d.y[key,col]),lead=int(d.lead[key,col]),
                before=float(d.prev[key,col]),models={},other={})
            for arm in trace:
                data["models"][arm]=json_ticket(tickets["reserve",arm],trace[arm])
                data["models"][arm]["case_p"]=float(d.p[arm][key,col])
            for mode in ("fixed","first","threshold"):
                data["other"][mode]=json_ticket(tickets[mode,"T-W"],None)
                del data["other"][mode]["steps"]
            return data
        if label:
            win=a if label=="added" else b
            j=np.where(d.assets==win.market)[0][0]
            h=int(np.searchsorted(d.t[idx],win.issue))
            prior=self.examples.get(label)
            if prior is None or (start,win.market)<(prior["start"],prior["market"]):
                self.examples[label]=sample(h,j,label)
        for i,j in zip(*np.nonzero(d.first[idx] & (d.y[idx]>2.))):
            h=idx[i]
            if a.status=="timely" and a.market==d.assets[j] and a.issue==d.t[h]:
                continue
            prior=self.examples.get("strong_miss")
            earlier=prior and (d.t[h],str(d.assets[j]))<(prior["origin"],prior["market"])
            if d.y[h,j]>self.high or (d.y[h,j]==self.high and earlier):
                self.high=float(d.y[h,j])
                self.examples["strong_miss"]=sample(i,j,"strong_miss")


class Unit:
    """One independent analyst with persistent per-policy cooldown and past scores."""
    def __init__(self,team,assets,warm,cases):
        self.team=team
        self.assets=assets
        self.warm=warm
        self.history=Memory()
        self.free={(m,a):np.zeros(len(assets),dtype="i8") for m in MODES for a in ARMS}
        self.cases=cases

    def run(self,d,losses,history_out=None):
        if not np.array_equal(d.assets,self.assets):
            raise ValueError("changed roster")
        x=np.stack([d.prev if arm=="prev" else d.p[arm] for arm in ARMS],axis=2)
        # Calendar exclusions are fixed: two hours at the start of each month.
        valid=np.arange(2,len(d.t))
        for start in np.unique(d.t[valid]//21600*21600):
            idx=valid[d.t[valid]//21600*21600==start]
            times,calm,scores=d.t[idx],d.calm[idx],x[idx]
            if history_out is not None:
                # A compact timing audit. The raw high ignores cooldown; best
                # retains only each policy's last *prior* shift cooldown.
                order=np.argsort(d.assets)
                for i,t in enumerate(times):
                    for j,arm in enumerate(ARMS[:3]):
                        market=calm[i]
                        high=scores[i,market,j].max() if market.any() else 0.
                        candidate=market & (self.free["reserve",arm]<=t)
                        available=order[candidate[order]]
                        k=available[np.argmax(scores[i,available,j])] if len(available) else -1
                        history_out.writerow((self.team,t,arm,high,
                            str(d.assets[k]) if k>=0 else "",scores[i,k,j] if k>=0 else ""))
            if start>=self.warm:
                reserve=self.history.continuation(times)
                tickets={};trace={}
                for mode in MODES:
                    for col,arm in enumerate(ARMS):
                        key=(mode,arm)
                        free=self.free[key]
                        prior=free.copy()
                        keep=mode=="reserve" and arm in ("T-W","T-IPD","T-X","T-K")
                        choice=dispatch(times,d.assets,calm,scores[:,:,col],reserve[:,col],
                                        free,mode,arm,keep=keep)
                        tickets[key]=result(d,idx,choice,self.team,int(start),mode,arm,prior,losses[key])
                        if keep:
                            trace[arm]=choice
                self.cases.visit(d,idx,self.team,int(start),tickets,trace)
                yield tickets
            # At the next shift boundary these scores are all observable,
            # irrespective of which outcomes have or have not settled.
            self.history.archive(times,calm,scores)
