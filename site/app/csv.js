/* Transform closed cells into the public 25-column block schema.
   This file is not part of the independent receiver. */
(()=>{
  "use strict";
  const header="start_unix,open,high,low,close,trades,quote_usdt,net_buy_usdt";
  function blocks(rows){
    const b=[];
    let prev=rows[0][4];
    for(let j=0;j<rows.length;j+=20){
      let r=0,n=0,q=0,net=0,hi=-Infinity,lo=Infinity,path=0,vol=0,pk=0,mc=0,pm=0,vm=0;
      let amin=0,absf=0,absm=0,minute=0,changes=0,active=0,endv=0,startv=0,endn=0,peakn=0;
      let rmax=0,flip=0,pr=0,qmax=0,fr=0,nm=0;
      for(let k=0;k<20;k++){
        const [ts,o,h,l,c,cnt,qty,f]=rows[j+k];
        const ret=(Math.log(c)-Math.log(prev))*1e4,sq=ret*ret;
        if(cnt>0){hi=Math.max(hi,h);lo=Math.min(lo,l);active++;}
        r+=ret;n+=cnt;q+=qty;net+=f;
        path+=Math.abs(ret);vol+=sq;
        if(Math.abs(ret)>pk){rmax=ret;pk=Math.abs(ret);}
        if(sq>0)changes++;
        if(k<5)startv+=sq;
        if(k>=15){endv+=sq;endn+=cnt;}
        peakn=Math.max(peakn,cnt);qmax=Math.max(qmax,qty);
        flip+=pr*ret;pr=ret;absf+=Math.abs(f);
        minute+=ret;nm+=cnt;fr+=f;
        if((k+1)%4===0){
          pm+=Math.abs(minute);vm+=minute*minute;
          mc=minute;amin+=+(nm>0);absm+=Math.abs(fr);
          minute=0;nm=0;fr=0;
        }
        prev=c;
      }
      if(!active)hi=lo=prev;
      const d=Math.max(q,1e-8),span=1e4*Math.log(hi/lo);
      b.push([r,span,pm,Math.sqrt(vm),n,q,net/d,amin,absm/d,mc,span>0?2e4*Math.log(prev/lo)/span-1:0,
        Math.sqrt(vol),pk,path,active,changes,Math.sqrt(startv),Math.sqrt(endv),endn,peakn,rmax,flip/Math.max(vol,1e-8),
        absf/d,qmax/d,Math.sign(net)!==Math.sign(r)?Math.abs(r):0]);
    }
    return b;
  }
  function read(text,u){
    const lines=text.trim().replace(/^\uFEFF/,"").split(/\r?\n/);
    if(lines[0].trim()!==header)throw Error("表头不一致，请按照样例 CSV 提供 8 列。");
    const use=lines.slice(1).filter(x=>x.trim()).slice(-6000);
    if(use.length!==6000)throw Error("需要 25 小时已闭合的 15 秒数据。现有 "+use.length+" 格，还缺 "+(6000-use.length)+" 格。");
    const rows=use.map(s=>s.split(",").map(x=>x.trim()?+x:NaN));
    const start=rows[0][0];
    if(!Number.isInteger(start)||start%300!==0)throw Error("最后 6000 格必须从五分钟整点开始。start_unix 为 UTC 秒。");
    rows.forEach((row,j)=>{
      const [t,o,h,l,c,n,q,f]=row;
      if(row.length!==8||!row.every(Number.isFinite)||t!==start+15*j||Math.min(o,h,l,c)<=0||!Number.isInteger(n)||n<0||q<0||Math.abs(f)>q+1e-6)
        throw Error("第 "+(j+1)+" 个 15 秒格的时间或成交字段有误。");
    });
    return {b:blocks(rows),t:start+90000,u};
  }
  globalThis.QCSV={header,blocks,read};
})();
