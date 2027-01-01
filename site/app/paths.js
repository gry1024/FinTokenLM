/* Paths at their native five-minute resolution. The generated buffer is
   kept in the state sequence, and is never scored or plotted as a return. */
(()=>{
  "use strict";
  const {D,S,$,$$,sum,num,pc,bp,quantile,range,hm,clamp,sign,esc}=Q;
  function aggregate(x,mode){
    let y=0;
    return [0,...x.map(p=>mode==="vol"?Math.sqrt(y+=p*p):(y+=p))];
  }
  const unit=(x,u)=>x.map(s=>s*u);
  function path(row,u,mode){
    return aggregate(unit(row.slice(1).map(r=>r[mode==="vol"?0:1]),u),mode);
  }
  function distribution(rows,units,mode){
    const paths=rows.map(x=>path(x,units,mode));
    return range(12).map(j=>{
      const z=paths.map(p=>p[j+1]).sort((a,b)=>a-b);
      return [.05,.1,.25,.5,.75,.9,.95].map(p=>quantile(z,p));
    });
  }
  function sample(x){
    const v=x.arms.word;
    const b=v.seq,obs=v.val;
    const draws=obs.length,days=draws/3;
    const vols=obs.map(row=>path(row,1,"vol")[12]),returns=obs.map(row=>path(row,1,"price")[12]);
    const p=Object.fromEntries(Object.entries(x.arms).map(([k,z])=>[k,z.p]));
    const id=range(3).flatMap(r=>range(Math.min(days,8)).map(j=>days*r+j));
    const stat=range(13).map(j=>{
      const w=Array(32).fill(0);b.forEach(row=>w[row[j][3]]+=1/draws);return w;
    });
    return {p,ar:vols.filter(a=>a>D.gate).length/draws,up:returns.filter(a=>a>1e-5).length/draws,
      context:x.context,branches:id.map(i=>b[i]),values:id.map(i=>obs[i]),
      word_ar_price_q:distribution(obs,1,"price"),word_ar_vol_q:distribution(obs,1,"vol"),
      word_ar_words:stat,word_ar_samples:vols.map((v,i)=>[v,returns[i],sum(obs[i].slice(1).map(r=>r[2]))/12]),
      seed:x.seed,ms:x.ms,encodeMS:x.encodeMS,measure:Object.fromEntries(Object.entries(x.arms).map(([k,z])=>[k,z.ms])),
      curves:Object.fromEntries(Object.entries(x.arms).map(([k,z])=>[k,z.curve])),
      distances:x.distances,fullSeq:b,fullValues:obs};
  }
  function nice(v){
    const scale=10**Math.floor(Math.log10(Math.max(1e-4,v)));
    return [1,1.5,2,2.5,3,4,5,6,8,10].find(k=>k>=v/scale)*scale;
  }
  const fmt=x=>num(x,Math.abs(x)<10&&x!==0?1:0);
  function draw(host,m){
    const {mode,t,u,gate,seq,truth,branch,focus,showAll=true}=m;
    const {width}=host.getBoundingClientRect(),ww=Math.max(220,Math.floor(width));
    const hh=Math.round(host.clientHeight)||238;
    const v=mode==="vol",small=ww<560,tiny=ww<400;
    const rows=seq["word_ar_"+mode+"_q"];
    const bands=[Array(7).fill(0),...rows.map(row=>unit(row,u))];
    const actual=truth?aggregate(v?truth.rv:truth.returns,mode):null;
    const paths=seq.values.map(row=>path(row,u,mode));
    const median=bands.map(r=>r[3]),line=paths[branch];
    const last=arr=>arr[arr.length-1];
    const all=[...bands.flat(),...line,...(actual||[])];
    if(v)all.push(gate);
    const lo=Math.min(0,...all),hi=Math.max(1,...all);
    const interval=nice((hi-lo)/4.95);
    const low=Math.floor(lo/interval)*interval,high=Math.ceil(hi/interval)*interval;
    const l=6+Math.max(3,...[low,high,interval,high-interval].map(y=>fmt(y).length))*7;
    const right=small?20:36,top=18,bottom=hh-29,area=ww-l-right;
    const x=j=>l+area*j/12,y=r=>top+(bottom-top)*(high-r)/(high-low);
    const xy=(v,j)=>x(j).toFixed(1)+","+y(v).toFixed(1);
    const commands=arr=>"M"+arr.map(xy).join("L");
    const ribbon=(a,b,color)=>`<path fill="${color}" d="${commands(bands.map(z=>z[a]))}L${bands.map((z,j)=>xy(z[b],j)).reverse().join("L")}Z"/>`;
    const guide=(z,attr="")=>`<path d="M${l} ${y(z)}H${ww-right}" ${attr}/>`;
    const tickText=(a,b,v,attr="")=>`<text x="${a}" y="${b}" ${attr}>${v}</text>`;
    const dot=(z,color,n=3.5)=>`<circle cx="${x(12)}" cy="${y(z)}" r="${n}" fill="${color}" stroke="#fff" stroke-width="1.6"/>`;
    const ticks=range(Math.round((high-low)/interval)+1).map(i=>low+interval*i);
    const ordinal=small?(tiny?[0,4,8,12]:[0,3,6,9,12]):[0,2,4,6,8,10,12];
    const bandColor="#e6edff",midColor="#cbdafe",main="#3457de",selected="#5273de",record="#008371";
    const labelGate=bp(gate,1);
    const gy=y(gate);
    const slack=(m,frac=.05)=>m>top+(bottom-top)*frac;
    const glyphText=`<g fill="#768196" font-size="${small?10:11}">${ticks.map(z=>guide(z,'stroke="'+(z===0?"#d6ddea":"#e9edf4")+'" stroke-dasharray="'+(z===0?"none":"3 3")+'"')+tickText(l-8,y(z)+3.6,fmt(z),'text-anchor="end"')).join("")}
      ${ordinal.map(j=>tickText(x(j),hh-6.5,hm(t+300+300*j),'text-anchor="middle"')).join("")}</g>`;
    const outside=actual?actual.map((w,j)=>j&&(w<bands[j][0]||w>bands[j][6])?`<circle class="fan-out" cx="${x(j)}" cy="${y(w)}" r="4.1" stroke="#ba601c" stroke-width="2.2" fill="#fff"><title>${hm(t+300+300*j)}　实测 ${bp(w,2)}，在 90% 带外</title></circle>`:"").join(""):"";
    const any=Number.isInteger(focus)&&focus>=0&&focus<=12;
    host.innerHTML=`<svg viewBox="0 0 ${ww} ${hh}" width="100%" height="${hh}" role="img" aria-label="未来一小时${v?"累计实现波动":"累计对数收益"}，情景中位数 ${bp(last(median))}${truth?"，实际 "+bp(last(actual)):""}">
    <defs><clipPath id="fan-mask"><rect x="${l-1}" y="0" width="${area+1}" height="${bottom+1}"/></clipPath></defs>
    ${glyphText}
    <g clip-path="url(#fan-mask)">
      ${ribbon(0,6,bandColor)}${ribbon(2,4,midColor)}
      ${!v?guide(0,'stroke="#a2b2d2" stroke-dasharray="4 4"'):""}
      ${showAll?paths.map(a=>`<path d="${commands(a)}" stroke="#8199d4" stroke-opacity=".28" fill="none" stroke-width=".85"/>`).join(""):""}
    </g>
    ${v?guide(gate,'stroke="#c57d33" stroke-dasharray="5 4" stroke-width="1.2"')+tickText(l+3,gy+(slack(gy,.065)?-6:14),"波动线 "+labelGate,'fill="#a6621c" font-size="11" stroke="#fff" stroke-width="3" paint-order="stroke"'):""}
    <path d="${commands(line)}" stroke="${selected}" fill="none" stroke-width="1.6" stroke-dasharray="5 3" stroke-linejoin="round"/>
    <path d="${commands(median)}" fill="none" stroke="${main}" stroke-linecap="round" stroke-width="2.3" stroke-linejoin="round"/>${dot(last(median),main,4)}
    ${actual?`<path class="realpath" d="${commands(actual)}" stroke="${record}" stroke-width="2.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>${dot(last(actual),record,4.5)}`:""}
    ${outside}
    ${any?`<line x1="${x(focus)}" x2="${x(focus)}" y1="${top}" y2="${bottom}" stroke="#6e7d9b" stroke-dasharray="3 4"/><circle cx="${x(focus)}" cy="${y(line[focus])}" r="4.5" fill="#fff" stroke="${selected}" stroke-width="2.5"/>`:""}
    <g class="hover-edge" visibility="hidden"><line y1="${top}" y2="${bottom}" stroke="#6e7d9b" stroke-dasharray="3 3"/><circle r="4" fill="${main}" stroke="white" stroke-width="2"/></g>
    </svg><div class="floating-value" hidden></div>`;
    const edge=$(".hover-edge",host),point=$("circle",edge),box=$(".floating-value",host);
    function hover(e){
      const slot=clamp(Math.round(12*(e.clientX-host.getBoundingClientRect().left-l)/area),0,12);
      const at=x(slot);
      edge.setAttribute("visibility","visible");edge.setAttribute("transform",`translate(${at} 0)`);
      point.setAttribute("cy",String(y(median[slot])));
      box.hidden=false;
      box.innerHTML=`<b>${hm(t+300+slot*300)} · ${v?"波动":"收益"} / bp</b>
        <div>中位数 <strong>${num(median[slot],1)}</strong></div>
        <div>中间 90% <strong>${num(bands[slot][0],1)} ～ ${num(bands[slot][6],1)}</strong></div>
        <div>路径 ${branch+1} <strong>${num(line[slot],1)}</strong></div>
        ${actual?`<div style="color:#7df0cd">真实${actual[slot]<bands[slot][0]||actual[slot]>bands[slot][6]?" · 带外":""} <strong>${num(actual[slot],1)}</strong></div>`:""}`;
      box.style.left=clamp(at>ww*.6?at-box.offsetWidth-13:at+13,0,ww-box.offsetWidth)+"px";
      return slot;
    }
    host.onpointermove=hover;
    host.onpointerleave=()=>{box.hidden=true;edge.setAttribute("visibility","hidden");};
    host.onclick=e=>{const j=hover(e);m.select?.(j);};
  }
  function watch(el,fn){
    let anim=0,w=0,h=0;
    const obs=new ResizeObserver(([entry])=>{
      const r=entry.contentRect;
      if(!r.width||!r.height||r.width===w&&r.height===h)return;
      w=r.width;h=r.height;
      cancelAnimationFrame(anim);anim=requestAnimationFrame(()=>fn(el));
    });
    obs.observe(el);fn(el);
    return ()=>{obs.disconnect();cancelAnimationFrame(anim);};
  }
  Object.assign(Q,{path,aggregate,distribution,sample,drawPaths:draw,watch});
})();
