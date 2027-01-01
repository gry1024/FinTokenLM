/* Rebuild the number of readers requested from the continuous probability only.
 * Labels have no effect on selection. A pending row uses the same wall clock
 * and the same billing rule but it cannot contribute to the error or savings. */
(()=>{
  "use strict";
  const line=.20, ceiling=4*line/3;
  const mix=(p,q)=>.75*p+.25*q;
  const selected=(p,floor=.1)=>p>=floor && p<ceiling;
  const blendChanged=(p,r)=>(p>=line)!==(r>=line);
  const zero=()=>({alerts:0,hits:0,loss:0,added:0,lost:0});
  function add(v,p,y,orig) {
    const called=p>=line;
    v.loss+=(p-y)**2;
    v.alerts+=called;
    if(y){
      v.hits+=called;
      v.added+=called && orig<line;
      v.lost+=!called && orig>=line;
    }
  }
  function aggregate(rows,tail,arm,floor,price,interval=false) {
    const hours=new Map(),gapByHour=[],events=[],top=[];
    const value=v=>v.hits*5-v.alerts;
    const origin=rows.t[0],n=rows.n,prior=rows.p__raw,other=rows["p__"+arm];
    const len=(rows.t[n-1]-origin)/3600+1;
    const profit=new Float64Array(len),weight=new Float64Array(len);
    const x=zero(),all=zero(),part=zero(),bins=new Uint32Array(40),calls=new Uint32Array(40);
    let asked=0,changes=0,kept=0,unresolved=0,unsettled=0,peak=0,active=0,totalEvents=0;
    let closest=Infinity,near=null,lastT=-1,at=null;
    function bill(t,p,s){
      const k=Math.min(39,Math.floor(p*100));
      bins[k]++;
      if(t!==lastT) {
        at=hours.get(t);
        if(!at){at={t,count:0,total:0};hours.set(t,at);}
        lastT=t;
      }
      at.total++;
      if(s){
        asked++;calls[k]++;
        if(++at.count===1)active++;
        if(at.count>peak)peak=at.count;
      }
    }
    for(let i=0;i<n;i++){
      const t=rows.t[i],p=prior[i],q=other[i],s=selected(p,floor);
      bill(t,p,s);
      const blended=mix(p,q),y=rows.y[i]>1;
      const final=s?blended:p;
      const j=(t-origin)/3600;
      totalEvents+=y;
      const diff=(Number(final>=line)-Number(p>=line))*(5*Number(y)-1);
      weight[j]++;profit[j]+=diff-Number(s)*price;
      add(x,p,y,p);add(all,blended,y,p);add(part,final,y,p);
      if(blendChanged(p,blended)){
        changes++;
        if(s)kept++;
        const e={i,t,p,q,final,blended,name:rows.assets[rows.asset[i]],ratio:rows.y[i],diff,y,s};
        if(s)events.push(e);else gapByHour.push(e);
        if(s&&(!top[0]&&diff>0||!top[1]&&diff<0))top[diff>0?0:1]=e;
      }
      if(!s&&p<floor&&Math.abs(blended-line)<closest){
        closest=Math.abs(blended-line);
        near={i,t,p,q,final,blended,name:rows.assets[rows.asset[i]],ratio:rows.y[i],diff,y,s};
      }
    }
    for(const r of tail){
      const p=r.p__raw,s=selected(p,floor);
      bill(r.t,p,s);
      if(s){
        unsettled++;profit[(r.t-origin)/3600]-=price;
        if(r["p__"+arm]==null||blendChanged(p,mix(p,r["p__"+arm])))unresolved++;
      }
    }
    const summary=(model,ask)=>({
      ...model,brier:model.loss/n,improvement:1-model.loss/x.loss,
      saving:value(model)-value(x),net:value(model)-value(x)-ask*price,ask,
      prevented:model.hits-x.hits,extra:model.alerts-x.alerts
    });
    const issued=n+tail.length;
    const ci=interval?Q.records.interval(profit,weight):null;
    return {issued,n,pending:tail.length,unresolved,unsettled,hours:hours.size,asked,changes,kept,peak,active,
      x:summary(x,0),all:summary(all,issued),part:summary(part,asked),
      events,gapByHour,top,near,totalEvents,ci,bins,calls};
  }
  /* The raw stage requests only X. The word encoder and its readers are not
   * executed until this particular market's X has crossed the lower threshold. */
  async function dispatch(input,floor,policy="part") {
    const first=await Q.S.run(input,{arms:["raw"],draws:0,onlyX:true});
    const p=first.arms.raw.p;
    const ask=policy==="all"||policy==="part"&&selected(p,floor);
    const second=ask?await Q.S.run(input,{arms:["word"],draws:0}):null;
    const q=second?.arms.word.p??null;
    const tokens=second?.context.slice(-3).map(v=>v[3])||[];
    const final=ask?mix(p,q):p;
    return {p,q,tokens,ask,final,flip:blendChanged(p,final),xms:first.ms,tms:second?.ms??0};
  }
  Q.allocate={line,ceiling,mix,selected,aggregate,dispatch};
})();
