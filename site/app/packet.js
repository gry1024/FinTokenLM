/* Same byte layout as tape.py. Body is one consecutive MSB-first bit stream.
   The 64-byte header is little endian. No prices, forecasts, or targets in it. */
((host)=>{
  "use strict";
  const width=[6,4,4,5],caps=[48,16,14,32],T=288;
  const expected="dda444a33ab2a915";
  const hex=a=>Array.from(a,x=>x.toString(16).padStart(2,"0")).join("");
  const bin=(x,k)=>x.toString(2).padStart(width[k],"0");
  function crc(bytes){
    let n=-1;
    for(let j=0;j<bytes.length;j++){
      if(j>=60&&j<64)continue;
      n^=bytes[j];
      for(let k=0;k<8;k++)n=(n>>>1)^(n&1?0xedb88320:0);
    }
    return (n^-1)>>>0;
  }
  function check(asset,t,u){
    if(!/^[A-Z0-9]{1,20}$/.test(asset))throw Error("资产代码需要 1 至 20 个大写字母或数字");
    if(!Number.isInteger(t)||t<=0||t>=2**32||t%300)throw Error("请使用五分钟整点的 UTC 秒");
    if(u.length!==3||!u.every(x=>Number.isFinite(x)&&x>0))throw Error("缺少波动、成交额或笔数的历史尺度");
  }
  function pack({asset,t,u,tokens},useW=true){
    check(asset,t,u);
    if(tokens.length!==T)throw Error("文件需要连续 288 个时点");
    const data=new Uint8Array(useW?748:568),view=new DataView(data.buffer),encoder=new TextEncoder();
    data.set(encoder.encode(useW?"QLM1":"QLI1"));
    view.setUint32(4,t,true);data.set(encoder.encode(asset),8);
    u.forEach((x,k)=>view.setFloat64(28+8*k,x,true));
    for(let j=0;j<8;j++)data[52+j]=parseInt(expected.slice(2*j,2*j+2),16);
    let b=64*8;
    for(const row of tokens)for(let k=0;k<(useW?4:3);k++){
      const x=row[k];
      if(!Number.isInteger(x)||x<0||x>=caps[k])throw Error("无效的分量编号");
      for(let r=width[k]-1;r>=0;r--,b++)data[b>>3]|=((x>>r)&1)<<(7-(b&7));
    }
    view.setUint32(60,crc(data),true);
    return data;
  }
  function unpack(bytes){
    const data=bytes instanceof Uint8Array?bytes:new Uint8Array(bytes);
    const decoder=new TextDecoder();
    const format=decoder.decode(data.slice(0,4)),hasW=format==="QLM1";
    if(!hasW&&format!=="QLI1")throw Error("请选择行为编码器导出的 .qlm 或 .qli 文件");
    if(data.length!==(hasW?748:568))throw Error("文件长度与分量数不符");
    const view=new DataView(data.buffer,data.byteOffset,data.length),tag=hex(data.slice(52,60));
    if(crc(data)!==view.getUint32(60,true))throw Error("文件内容不完整");
    if(tag!==expected)throw Error("不属于此版词典，请使用当时的读者");
    const asset=decoder.decode(data.slice(8,28)).replace(/\0+$/,""),t=view.getUint32(4,true);
    const u=[0,1,2].map(j=>view.getFloat64(28+8*j,true));check(asset,t,u);
    const tokens=[];let b=64*8;
    for(let j=0;j<T;j++){
      const row=[];
      for(let k=0;k<(hasW?4:3);k++){
        let x=0;
        for(let r=width[k]-1;r>=0;r--,b++)x=x*2+((data[b>>3]>>(7-(b&7)))&1);
        if(x>=caps[k])throw Error("存在超出范围的分量");
        row.push(x);
      }
      tokens.push(row);
    }
    return {format,asset,t,u,book:tag,tokens};
  }
  function download(bytes,name){
    const a=document.createElement("a");
    a.download=name;
    const url=URL.createObjectURL(new Blob([bytes],{type:"application/octet-stream"}));
    a.href=url;document.body.appendChild(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),3000);
  }
  // The reader below never uses a tape of market observations. Every invocation
  // creates a clean worker and receives only the packet and shared parameters.
  async function receive(bytes,bundle,draws=128){
    const q=unpack(bytes);
    const run=QInfer.worker(bundle,{once:true});
    const forecast=await run({t:q.t,tokens:q.tokens},{draws,sampleBase:q.format==="QLI1",seed:q.t,batch:batch(q.asset)});
    return {packet:q,forecast};
  }
  function batch(asset){
    const slots="ADA ASTR ATOM BTC CHR DOT ETC ETH GLM KAVA NEAR ONE STX SUI UNI XLM".split(" ");
    const slot=slots.indexOf(asset);
    return slot<0?{size:1,slot:0}:{size:slots.length,slot};
  }
  function from64(s){
    const bytes=atob(s);return Uint8Array.from(bytes,c=>c.charCodeAt(0));
  }
  async function archive(raw){
    const stream=new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"));
    const bytes=new Uint8Array(await new Response(stream).arrayBuffer());
    const n=bytes.length/748;
    if(!Number.isInteger(n)||n<2)throw Error("月份文件须由连续的 .qlm 文件组成。");
    const packets=Array.from({length:n},(_,i)=>unpack(bytes.subarray(i*748,(i+1)*748)));
    const first=packets[0];
    if(packets.some((p,i)=>p.t!==first.t+i*86400||p.asset!==first.asset||p.u.some((v,j)=>v!==first.u[j])))
      throw Error("月份文件的时点、币种或尺度不连续。");
    const all=packets.flatMap(p=>p.tokens);
    const origin=first.t-86400;
    const start=first.t+3600,end=packets.at(-1).t;
    function window(t,hasW=true){
      const stop=(t-origin)/300;
      if(t<start||t>end||!Number.isInteger(stop))throw Error("要保留前一小时预热，需选有完整历史的五分钟收盘时点");
      return pack({asset:first.asset,u:first.u,t,tokens:all.slice(stop-T,stop)},hasW);
    }
    return {start,end,asset:first.asset,u:first.u,n,window};
  }
  host.QPacket={batch,pack,archive,from64,unpack,download,receive,hex,bin,width,caps,expected};
})(globalThis);
