"""Self-financing, long-only execution of a pre-set hourly order.

All cash values are in USDT. An inventory is carried as its current marked
quote value. Sell instructions specify units at the t mark and buy instructions
specify quote amounts. Nothing uses future returns to pick the target.
"""
from policy import *

START_CASH=10000.
SCENARIOS={
    "buffer":dict(lag=0,adverse=False,cap=None),
    "delayed":dict(lag=1,adverse=False,cap=None),
    "adverse":dict(lag=1,adverse=True,cap=None),
    "liquid":dict(lag=1,adverse=False,cap=.01),
}
def mark_only(t,pos,log_return,fee_bp):
    """Original close-to-close marking. At a target, weights refer to net wealth."""
    w=pos/pos.shape[1]
    fee=fee_bp/10000.
    move=np.expm1(log_return/1.e4)
    gross=1+(move*w).sum(1)
    after=w*(1+move)/gross[:,None]
    linked=np.diff(t)==3600
    previous=np.vstack((np.zeros((1,w.shape[1])),after[:-1]*linked[:,None]))
    charge=np.zeros(len(t))
    for _ in range(7):
        turn=np.abs(w*(1-charge[:,None])-previous).sum(1)
        charge=turn*fee
    close=after.sum(1)*np.r_[~linked,True]
    final=(1-charge)*gross*(1-close*fee)
    nav=np.cumprod(final)
    before=np.r_[1.,nav[:-1]]
    value=turn+(1.-charge)*gross*close
    return dict(fee_bp=fee_bp,growth=nav[-1]-1,turnover=value.sum(),
        fee_USDT=START_CASH*fee*(before*value).sum(),
        drawdown=(1-nav/np.maximum.accumulate(np.maximum(nav,1.))).max(),
        worst=final.min()-1,best=final.max()-1,net_std=np.std(final,ddof=1),
        position=w.sum(1).mean())

def prices(close,width,from_low,adverse):
    # An OHLC summary cannot identify VWAP or the spread. The scenarios are
    # indicative prices, not assertions about the executable market.
    high=width-from_low
    low=-from_low
    if adverse:
        return close*np.exp(high/1.e4),close*np.exp(low/1.e4)
    mid=close*np.exp((low+high)/2.e4)
    return mid,mid

def transact(holding,cash,want,buy,sell,amount,fee,cap):
    """A fill proxy under an original cash-buy / unit-sell instruction.

    Execution volume caps belong to the realized fill, never to the instructions.
    Sells are funded by existing inventory. Buys below the cash constraint are
    scaled together. The intrablock sequencing is a simulation assumption.
    """
    buy_plan=np.maximum(want,0.)
    sell_plan=np.minimum(np.maximum(-want,0.),holding)*sell
    limit=np.where(amount>0,np.inf if cap is None else amount*cap,0.)
    sales=np.minimum(sell_plan,limit)
    buys=np.minimum(buy_plan,limit)
    new_cash=cash+sales.sum(1)*(1-fee)
    sufficient=np.minimum(1.,new_cash/(buys.sum(1)*(1+fee)).clip(1.e-12))
    buys*=sufficient[:,None]
    new_cash-=buys.sum(1)*(1+fee)
    shares=holding-sales/sell+buys/buy
    if new_cash.min()<-1.e-6 or shares.min()<-1.e-6:
        raise ArithmeticError("spot ledger overdrawn")
    return shares.clip(min=0),new_cash.clip(min=0),buys+sales,buy_plan+sell_plan

def book(part,d,plans,labels,name,lag=1,adverse=False,cap=None,fee_bp=5.,
         initial_cash=START_CASH,minimum=0.,carry=False):
    count,arms,assets=plans.shape
    fee=fee_bp/1.e4
    link=np.r_[np.diff(d["t"])==3600,False]
    c=np.exp(d["ret"]/1.e4)
    v05=c[:,:,0]
    end_fill=v05*c[:,:,1] if lag else v05
    v60=np.prod(c[:,:,:12],axis=2)
    buyer,seller=prices(end_fill,d["width"][:,:,lag],d["from_low"][:,:,lag],adverse)
    q=d["amount"][:,:,lag]
    first=(d["rv"][:,:,1]/d["gate"])**2
    other=(d["y"]**2-first).clip(min=0)
    cash=np.full(arms,initial_cash,float)
    holdings=np.zeros((arms,assets))
    active=np.zeros_like(holdings,bool)
    totals={k:np.zeros(arms,float) for k in
        ("plans","traded","fees","turns","orders","small","rejected","partial","over1","zero","missing",
         "blocked_exit","stranded","late_exit","spells","held","steps","exec_over","exec_over2","exec_excess",
         "exec_under","exec_cash","liquidated","terminal_volume","terminal_traded")}
    record={k:np.empty((count,arms)) for k in
            ("boundary","filled","turn","marked","exec_track","exp_return","desired","paid","unfilled")}
    def add_trades(done,desired,amount,nav,terminal=False):
        volume=done.sum(1)
        asked=desired.sum(1)
        totals["plans"]+=asked
        totals["traded"]+=volume
        totals["turns"]+=volume/nav
        totals["fees"]+=volume*fee
        order=desired>1.e-7
        totals["orders"]+=order.sum(1)
        totals["small"]+=((done>1.e-7)&(done<5.)).sum(1)
        totals["rejected"]+=(order&(done<1.e-7)).sum(1)
        totals["partial"]+=((done>1.e-7)&(done<desired-1.e-7)).sum(1)
        totals["zero"]+=(order&(amount<=0)).sum(1)
        totals["over1"]+=((done>1.e-7)&(done>.01*amount)).sum(1)
        if terminal:
            totals["terminal_volume"]+=asked
            totals["terminal_traded"]+=volume
        else:
            totals["missing"]+=asked-volume
        return volume
    for i in range(count):
        nav=cash+holdings.sum(1)
        target=plans[i]*(nav/assets)[:,None]
        want=target-holdings
        if minimum:
            want[np.abs(want)<minimum]=0.
        old_close=holdings*v05[i]
        initial=cash+old_close.sum(1)
        pre=old_close*(assets/initial[:,None])
        new,cash,done,asked=transact(holdings,cash,want,buyer[i],seller[i],q[i],fee,cap)
        volume=add_trades(done,asked,q[i],nav)
        record["desired"][i]=asked.sum(1)
        record["unfilled"][i]=asked.sum(1)-volume
        post=new*end_fill[i]
        post_nav=cash+post.sum(1)
        positions=post*(assets/post_nav[:,None])
        record["boundary"][i]=initial if lag else post_nav
        record["filled"][i]=positions.mean(1)
        # During the delayed execution strip, charge the old exposure for the
        # full five minutes. Subsequent strips use the new marked exposure.
        utilized=np.sqrt((pre if lag else positions)**2*first[i]+positions**2*other[i])
        err=utilized-1.
        record["exec_track"][i]=(err**2).mean(1)
        totals["exec_over"]+=(err>0).sum(1)
        totals["exec_over2"]+=(err>1).sum(1)
        totals["exec_excess"]+=(err.clip(min=0)**2).sum(1)
        totals["exec_under"]+=(err.clip(max=0)**2).sum(1)
        totals["exec_cash"]+=cash/post_nav
        filled=post>1.e-6
        totals["spells"]+=(filled&~active).sum(1)
        totals["held"]+=filled.sum(1)
        active=filled
        holdings=new*v60[i]
        if not link[i]:
            # A scheduled liquidation starts 60 minutes after the last origin.
            # If participation binds, the rest of this UTC day is used to exit.
            j=d["month"][i]
            for extra in range(12):
                def series(k):
                    return d[k][i,:,12] if extra==0 else d["exit_"+k][j,extra-1]
                gross=np.exp(series("ret")/1.e4)
                bp,sp=prices(gross,series("width"),series("from_low"),adverse)
                cap_now=series("amount")
                left,cash,done,asked=transact(holdings,cash,-holdings,bp,sp,cap_now,fee,cap)
                holdings=left*gross
                volume+=add_trades(done,asked,cap_now,nav,True)
                if extra==0:
                    totals["blocked_exit"]+=(holdings>1.e-6).sum(1)
                    totals["late_exit"]+=holdings.sum(1)
                if holdings.max()<1.e-7: break
            totals["stranded"]+=holdings.sum(1)
            totals["liquidated"]+=(holdings>1.e-6).sum(1)
            # No assumed quotation beyond available data. Assign zero cash recovery
            # in the explicit stress case, retaining the last marks separately.
            if carry:
                if i+1<count and d["t"][i+1]-d["t"][i]!=7200:
                    raise ValueError("cannot carry across an unobserved interval")
                active=holdings>1.e-6
            else:
                holdings.fill(0.)
                active.fill(False)
        record["paid"][i]=volume*fee
        record["turn"][i]=volume/nav
        record["marked"][i]=cash+holdings.sum(1)
    ending=record["marked"].copy()
    ending[:-1][link[:-1]]=record["boundary"][1:][link[:-1]]
    returns=ending/np.vstack((np.full((1,arms),initial_cash),ending[:-1]))-1
    record["exp_return"][:]=returns
    record["nav"]=ending
    np.savez_compressed(CACHE_LOCAL/f"{part}_{name}_ledger.npz",
        names=np.array(labels),t=d["t"],**record)
    rows=[]
    for j,(family,arm) in enumerate(labels):
        key=lambda k:float(totals[k][j])
        paid=key("traded")-key("terminal_traded")
        planned=key("plans")-key("terminal_volume")
        n=assets*count
        r=returns[:,j]; val=ending[:,j]
        rows.append(dict(sample=part,scenario=name,fee_bp=fee_bp,family=family,model=arm,
            net=val[-1]/initial_cash-1,nav=val[-1],initial=initial_cash,
            final_cash=cash[j],final_mark=holdings[j].sum(),worst=r.min(),best=r.max(),
            worst_utc=stamp(d["t"][np.argmin(r)]),net_std=r.std(ddof=1),
            drawdown=(1-val/np.maximum.accumulate(np.maximum(val,initial_cash))).max(),
            turnover=key("turns"),fee_USDT=key("fees"),quote_traded=key("traded"),
            avg_alloc=record["filled"][:,j].mean(),target_alloc=plans[:,j,:].mean(),
            active=key("held")/n,spells=int(key("spells")),
            mean_spell_hours=key("held")/max(1,key("spells")),
            hours_at_full=record["filled"][:,j].sum(),
            exec_track=record["exec_track"][:,j].mean(),exec_excess=key("exec_excess")/n,
            exec_under=key("exec_under")/n,exec_over=int(key("exec_over")),exec_over2=int(key("exec_over2")),
            open_order_fill=paid/planned if planned else 1.,
            blocked_exit=int(key("blocked_exit")),late_exit_mark=key("late_exit"),
            stranded_USDT=key("stranded"),unresolved=int(key("liquidated")),
            orders=int(key("orders")),zero_volume_orders=int(key("zero")),
            below5_fills=int(key("small")),rejected=int(key("rejected")),
            partial=int(key("partial")),over1pct=int(key("over1"))))
    return rows

def main():
    rows=[];mark=[];liq=[]
    for part in SPLITS:
        d=output(part)
        p=plans(d)
        for key in ("buffer","delayed"):
            q=d["amount"][:,:,int(key=="delayed")]
            liq.append(dict(sample=part,window=key,n=q.size,zero=(q==0).sum(),q10=np.quantile(q,.1),
                       median=np.median(q),q90=np.quantile(q,.9),below_62500=(q<62500).mean()))
        for (family,key),a in p.items():
            for fee in (0,2,5,10):
                z=mark_only(d["t"],a,d["net"],fee)
                mark.append(dict(sample=part,family=family,model=key,**z))
        labels=list(p)
        cube=np.stack(list(p.values()),axis=1)
        del p
        note(part,"closings")
        for name,options in SCENARIOS.items():
            z=book(part,d,cube,labels,name,**options)
            rows.extend(z)
            note(part,name)
        del d,cube
        write_rows("execution",rows)
        write_rows("mark",mark)
        write_rows("liquidity",liq)
if __name__=="__main__":
    main()
