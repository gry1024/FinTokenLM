/* Read the same tensors from the local snapshot or the optional loopback server. */
(() => {
  "use strict";
  const Q = globalThis.QStudio = {};
  const loaded = new Map(), files = new Map(), active = new Map();
  const base = new URL("./site/data/", document.baseURI);
  function script(name) {
    if (!loaded.has(name)) loaded.set(name,new Promise((resolve,reject) => {
      const s = document.createElement("script");
      s.async = true;
      s.src = new URL(name+".js",base).href;
      s.onload = () => resolve();
      s.onerror = () => {
        loaded.delete(name);
        reject(Error("缺少数据文件 site/data/"+name+".js"));
      };
      document.head.append(s);
    }));
    return loaded.get(name);
  }
  function un64(str) {
    const s = atob(str), data = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) data[i]=s.charCodeAt(i);
    return data;
  }
  async function unpack(text) {
    if (typeof text !== "string") return text;
    const stream = new Blob([un64(text)]).stream().pipeThrough(new DecompressionStream("gzip"));
    return JSON.parse(await new Response(stream).text());
  }
  async function fetchFile(name) {
    if (!(name in QData)) await script(name);
    const value = await unpack(QData[name]);
    if (name.startsWith("session/")) {
      const rows = [...files.keys()].filter(k=>k.startsWith("session/"));
      for (const k of rows.slice(0,-3)) files.delete(k);
    }
    return value;
  }
  function file(name) {
    if (!files.has(name)) files.set(name,fetchFile(name).catch(err=>{files.delete(name);throw err;}));
    return files.get(name);
  }
  const arrays = {float64:Float64Array,float32:Float32Array,int64:BigInt64Array,
    int32:Int32Array,int16:Int16Array,int8:Int8Array,uint8:Uint8Array,uint16:Uint16Array,uint32:Uint32Array};
  const raw = new WeakMap();
  function row(x, i, start=0, end=x.shape[1]) {
    if (!raw.has(x)) {
      if (!arrays[x.dtype]) throw Error("未知数据格式 "+x.dtype);
      raw.set(x,new arrays[x.dtype](un64(x.bytes).buffer));
    }
    const a = raw.get(x), size=x.shape.slice(2).reduce((n,k)=>n*k,1);
    const depth=x.shape.length, stride=x.shape[1]*size;
    function split(index,level,width) {
      const count=x.shape[level];
      if (level===depth-1) return Array.from(a.subarray(index,index+count),Number);
      return Array.from({length:count},(_,j)=>split(index+j*width/count,level+1,width/count));
    }
    if (depth===1) return Number(a[i]);
    const left=i*stride+start*size;
    if (depth===2) return Array.from(a.subarray(left,left+end-start),Number);
    return Array.from({length:end-start},(_,j)=>split(left+j*size,2,size));
  }
  async function forecast(t,i) {
    const frames=await file("session/"+Math.floor(t/3600));
    return unwrap(frames[t],i);
  }
  function unwrap(record,i) {
    if (!record) throw Error("这次起报没有封存预测。");
    const pick = d => Object.fromEntries(Object.entries(d).map(([k,v])=>[k,row(v,i)]));
    return { ...pick(record.pred), actual:record.actual?pick(record.actual):null };
  }
  async function history(t,i) {
    const list = await file("tapes");
    const span = list.find(z=>z.start <= t-90000 && z.end >= t);
    if (!span) throw Error("此时点缺少 25 小时连续记录");
    const end=(t-span.start)/300;
    return {t, b:row(span.values,i,end-300,end),u:QData.catalog.units[i]};
  }
  let wasm;
  async function run(input,setup={}) {
    if (!wasm) wasm=script("model").then(()=>QInfer.worker(QModel));
    return (await wasm)(input,setup);
  }
  function params() {
    const [page,options]=location.hash.slice(1).split("?");
    return {page:page||"write",...Object.fromEntries(new URLSearchParams(options||""))};
  }
  function route(page,opts={}) {
    const q = new URLSearchParams(Object.entries(opts).filter(([,x])=>x!=null));
    return "#"+page+(q.size?"?"+q:"");
  }
  async function api(path, options={}) {
    if (location.protocol==="file:") throw Error("离线模式无法连接本机行情。");
    const reply=await fetch("/api/"+path,{cache:"no-store",...options});
    let data;
    try {data=await reply.json();} catch (_) {throw Error("请用项目的 app.py 启动行情服务。");}
    if (!reply.ok) throw Error(data.error||"服务暂时不可用。");
    return data;
  }
  function download(name,text,type="text/csv;charset=utf-8") {
    const a=document.createElement("a"),url=URL.createObjectURL(new Blob([text],{type}));
    a.href=url; a.download=name;
    document.body.append(a); a.click(); a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),5000);
  }
  function csv(name, rows) {
    const esc=x=>x==null?"":'"'+String(x).replaceAll('"','""')+'"';
    download(name,"\ufeff"+rows.map(r=>r.map(esc).join(",")).join("\r\n"));
  }
  Object.assign(Q,{file,row,active,forecast,unwrap,history,run,params,route,api,download,csv});
})();
