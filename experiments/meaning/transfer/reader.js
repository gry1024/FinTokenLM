/* A Q22 record consists entirely of an index, a probability table and a stream of unsigned words.
   It can be opened from a local file without network or WebAssembly support. */
(function(root){
  "use strict";
  const from64=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
  const starts=[0,8,13,16,19,22];
  const labels=["相对波动","相对笔数","净位移","主动净买","单跳集中"];
  const type=j=>starts.findIndex(k=>k>j)-1;
  const task=(h,j)=>{
    const n=Number(h.fields[j].split(">")[1]),f=type(j);
    return labels[f]+" > "+(f<2?n+" 倍":f>2?Math.round(n*100)+"%":String(n));
  };
  function header(value,format){
    const file=typeof value==="string"?from64(value):new Uint8Array(value);
    const end=file.indexOf(10);
    if(end<=0||end>8000)throw Error("未找到归档目录");
    const meta=JSON.parse(new TextDecoder().decode(file.subarray(0,end)));
    if(meta.format!==format)throw Error("请选择 "+format+" 文件");
    const n=meta.series.reduce((x,r)=>x+r[1],0);
    const id=JSON.stringify([meta.months,meta.series]);
    return {file,end:end+1,meta,n,id};
  }
  function open(value){
    const {file,end,meta,n,id}=header(value,"Q22");
    const w=meta.bits,L=1<<w,payload=end+44*L;
    if(w<1||w>8||Math.ceil(n*w/8)+payload!==file.length)throw Error("位宽、长度或格式错误");
    const buf=new DataView(file.buffer,file.byteOffset+end,44*L);
    const table=Array.from({length:L},(_,c)=>Array.from({length:22},(_,j)=>buf.getUint16(c*44+2*j,true)/10000));
    const words=new Uint8Array(n);
    for(let i=0,b=0;i<n;i++,b+=w){
      const k=payload+(b>>3);
      words[i]=(((file[k]<<8)|(file[k+1]||0))>>(16-w-(b&7)))&(L-1);
    }
    const hours=meta.months.flatMap(([first,n])=>Array.from({length:n},(_,i)=>first+3600*i));
    let offset=0;
    const series=meta.series.map(([asset,n])=>{
      const begin=offset;
      offset+=n;
      return {asset,n,begin};
    });
    return {file,meta,n,w,L,id,table,words,hours,series,end,payload};
  }
  function actual(value,h){
    const {file,end,n,id}=header(value,"Y22");
    if(id!==h.id||file.length!==end+Math.ceil(n*22/8))throw Error("不是同一批时间或交易对的结局");
    const result=new Uint32Array(n);
    for(let i=0,b=0;i<n;i++){
      let y=0;
      for(let j=0;j<22;j++,b++)y|=((file[end+(b>>3)]>>(7-b%8))&1)<<j;
      result[i]=y;
    }
    return result;
  }
  function score(h,y,begin=0,end=h.n){
    // Count each combination of word, question and outcome once. The five families keep equal weight.
    const yes=Array.from({length:h.L},()=>new Uint32Array(22));
    const sizes=new Uint32Array(h.L);
    for(let i=begin;i<end;i++){
      const code=h.words[i],r=yes[code],v=y[i];
      sizes[code]++;
      for(let j=0;j<22;j++)r[j]+=(v>>j)&1;
    }
    const n=end-begin,by=Array(22).fill(0),total=Array(22).fill(0);
    for(let i=0;i<h.L;i++){
      for(let j=0;j<22;j++){
        const p=h.table[i][j],v=yes[i][j];
        by[j]+=(p*p*(sizes[i]-v)+(1-p)*(1-p)*v)/n;
        total[j]+=v;
      }
    }
    const fam=labels.map((_,k)=>by.slice(starts[k],starts[k+1]).reduce((a,b)=>a+b,0)/(starts[k+1]-starts[k]));
    return {n,by,fam,total,score:fam.reduce((a,b)=>a+b,0)/5};
  }
  root.Q22={open,actual,score,task,labels,starts,type,from64};
})(globalThis);
