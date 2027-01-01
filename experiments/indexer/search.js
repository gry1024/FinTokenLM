/* QIndex requires QPacket. Only verify() sees a separate sheet of known outcomes. */
((root)=>{
  "use strict";
  const queries="ABCDEF";
  function indices(pair,minutes){
    const i=queries.indexOf(pair[0]),j=queries.indexOf(pair[1]),gap=minutes/5;
    if(pair.length!==2||Math.min(i,j)<0||!Number.isInteger(gap)||gap<1||gap>11)
      throw Error("请选择两个条件和 5 至 55 分钟的间距上限");
    return [i,j,gap];
  }
  async function open(streams,readers){
    const {from64,unpack,expected}=root.QPacket;
    if(expected!==readers.book)throw Error("月档与检索标定不属于同一本词典");
    const markets=[];
    for(const [asset,text] of Object.entries(streams.markets)){
      const body=new Blob([from64(text)]).stream().pipeThrough(new DecompressionStream("gzip"));
      const raw=new Uint8Array(await new Response(body).arrayBuffer());
      const ids=[];
      let first;
      for(let i=0;i<raw.length;i+=748){
        const record=unpack(raw.subarray(i,i+748));
        if(!first)first=record;
        if(record.format!=="QLM1"||record.asset!==asset||record.t!==(first.t+i/748*86400)||
           record.u.some((v,j)=>v!==first.u[j]))throw Error("同一品种的日档需要连续");
        ids.push(...record.tokens);
      }
      markets.push({asset,ids,u:first.u,start:first.t-86400,tables:new Map()});
    }
    return {markets,readers};
  }
  function build(market,model,params){
    if(market.tables.has(model))return market.tables.get(model);
    if(!params)throw Error("模型选 W 或 IPD");
    const {weights,starts}=params,mag=Math.max(0,Math.min(15,Math.floor(Math.log2(market.u[2]))));
    const table=new Float64Array(6*market.ids.length);
    const ind=[0,0,0,0,mag,0,0];
    for(let k=0;k<market.ids.length;k++){
      const [i,p,d,w]=market.ids[k];
      ind[1]=i;ind[2]=p;ind[3]=d;ind[5]=p?Math.max(1,Math.min(23,mag+p-7)):0;ind[6]=w;
      const t=k*6;
      for(let j=0;j<starts.length;j++){
        const coef=weights[starts[j]+ind[j]];
        for(let l=0;l<6;l++)table[t+l]+=coef[l];
      }
      for(let j=t;j<t+6;j+=2){
        const a=Math.exp(table[j]),b=Math.exp(table[j+1]),den=1+a+b;
        table[j]=a/den;table[j+1]=b/den;
      }
    }
    market.tables.set(model,table);
    return table;
  }
  function score(table,first,i,j,gap,last){
    let empty=1,found=0;
    last.fill(0);
    for(let k=first;k<first+12;k++){
      const a=table[6*k+i],b=table[6*k+j],both=i===j?a:((i>>1)===(j>>1)?0:a*b);
      const neither=1-a-b+both;
      let alive=0;
      for(let l=0;l<gap;l++)alive+=last[l];
      found+=b*alive;
      const born=empty*a+alive*(a-both);
      empty=empty*(1-a)+last[gap-1]*neither;
      for(let l=gap-1;l>0;l--)last[l]=last[l-1]*neither;
      last[0]=born;
    }
    return found;
  }
  function best(ab,gap){
    let top=-1,pair;
    for(let i=0;i<11;i++)for(let j=i+1;j<Math.min(12,i+gap+1);j++){
      const val=ab[i][0]*ab[j][1];
      if(val>=top){top=val;pair=[i,j];}
    }
    return pair;
  }
  function search(lib,pair="AB",{model="W",minutes=30,take=10,asset=""}={}){
    const [i,j,gap]=indices(pair,minutes),last=new Float64Array(gap);
    const out=[];
    for(const m of lib.markets){
      if(asset&&m.asset!==asset)continue;
      const reader=build(m,model,lib.readers[model]),list=[];
      for(let k=0;k<m.ids.length;k+=12){
        list.push({k,score:score(reader,k,i,j,gap,last)});
      }
      list.sort((x,y)=>y.score-x.score||x.k-y.k);
      for(let z=0;z<Math.min(list.length,take);z++){
        const {k,score}=list[z],ids=m.ids.slice(k,k+12);
        const ab=ids.map((_,l)=>[reader[6*(k+l)+i],reader[6*(k+l)+j]]);
        out.push({asset:m.asset,rank:z+1,t:m.start+k*300,pair,model,minutes,score,ids,ab,guess:best(ab,gap)});
      }
    }
    return out;
  }
  function verify(hits,audit){
    const trit=(v,i)=>Math.floor(v/3**(i>>1))%3===1+(i&1);
    const pairs=(rows,gap)=>{
      const out=[];
      for(let a=0;a<11;a++)if(rows[a][0])for(let b=a+1;b<Math.min(12,a+gap+1);b++)
        if(rows[b][1])out.push([a,b]);
      return out;
    };
    return hits.map(h=>{
      const [i,j,gap]=indices(h.pair,h.minutes);
      const at=audit.assets.indexOf(h.asset),hour=(h.t-audit.start)/3600;
      if(at<0||hour<0||hour>=audit.hours||!Number.isInteger(hour))throw Error("没有这个小时的核验数据");
      const p=(at*audit.hours+hour)*12;
      const facts=audit.cells.slice(p,p+12).map(v=>[trit(v,i),trit(v,j)]);
      const matches=pairs(facts,gap);
      return {...h,facts,matches,correct:matches.length>0,opposite:pairs(facts.map(([a,b])=>[b,a]),gap).length>0};
    });
  }
  root.QIndex={open,search,verify};
})(globalThis);
