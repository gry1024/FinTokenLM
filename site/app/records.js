/* Optional per-origin observations, same columns and values as data/proof/read.py. */
(() => {
  "use strict";
  const sets = new Map(), decoded=new Map();
  const types={float32:Float32Array,float64:Float64Array,uint32:Uint32Array,uint16:Uint16Array,uint8:Uint8Array};
  async function load(g) {
    if(!sets.has(g))sets.set(g,new Promise((resolve,reject)=>{
      const s=document.createElement("script");
      const [family,part]=g.split("/");
      const special={stack:part==="summer"?"experiments/prior/stack/summer/web-":"experiments/prior/stack/fresh/web-",calibrated:"experiments/prior/mechanism/web-",shared:"experiments/prior/mechanism/shared-",
        schedule:"site/data/schedule/",calplan:"experiments/recovery/schedule/web-"}[family];
      const key=special?g:"observations/"+g;
      const path=special?special+part+".js":"data/proof/data/"+g+".js";
      s.src=new URL(path,document.baseURI).href;
      s.onload=()=>{
        // Releasing the original strings keeps memory bounded on a laptop or phone.
        const z=globalThis.QData[key];
        delete globalThis.QData[key];s.remove();resolve(z);
      };
      s.onerror=()=>{sets.delete(g);s.remove();reject(Error("无法打开 "+g+" 的逐行数据，请完整解压本地项目。"));};
      document.head.append(s);
    }));
    for(const key of [...sets.keys()]){
      if(key===g||sets.size<=2)continue;
      sets.delete(key);decoded.delete(key);
    }
    return sets.get(g);
  }
  async function unpack(z) {
    const s=atob(z.bytes),b=new Uint8Array(s.length);
    for(let i=0;i<s.length;i++)b[i]=s.charCodeAt(i);
    const stream=new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"));
    return new types[z.dtype](await new Response(stream).arrayBuffer());
  }
  async function read(g,keys) {
    const z=await load(g);
    const columns=decoded.get(g)||{};
    decoded.set(g,columns);
    const rows={group:g,n:z.n,hours:z.hours,assets:z.assets,months:z.months};
    if(z.calibrated)Object.assign(rows,{after:z.calibrated,before:z.uncalibrated});
    if(z.stats)rows.stats=z.stats;
    if(g.startsWith("shared/")){
      const {columns,...summary}=z;
      rows.stats=summary;
    }
    await Promise.all(keys.map(async k=>{
      if(!columns[k])columns[k]=unpack(z.columns[k]);
      rows[k]=await columns[k];
    }));
    return rows;
  }
  function download(header,lines,file){
    const url=URL.createObjectURL(new Blob(["\uFEFF",header+"\r\n",...lines],{type:"text/csv;charset=utf-8"}));
    const a=document.createElement("a");
    a.href=url;a.download=file;a.click();setTimeout(()=>URL.revokeObjectURL(url),30000);
  }
  // Circular moving-block pairs, including empty hours between observations.
  // Custom scenarios use a browser-local fixed draw sequence; the published rule
  // uses the original NumPy draws from src/cohort/joint.py and is relayed verbatim.
  function interval(values,weight,block=168,reps=6000){
    const n=weight.length;
    if(n<=block)return null;
    const cs=new Float64Array(n+block+1),cw=new Float64Array(n+block+1);
    for(let i=0;i<n+block;i++){
      cs[i+1]=cs[i]+values[i%n];cw[i+1]=cw[i]+weight[i%n];
    }
    let seed=22017+block;
    const random=()=>{
      seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;
      return (seed>>>0)/4294967296;
    };
    const scores=[];
    for(let b=0;b<reps;b++) {
      let sum=0,den=0;
      for(let j=0;j<n;j+=block){
        const i=Math.floor(n*random()),k=Math.min(n-j,block);
        sum+=cs[i+k]-cs[i];den+=cw[i+k]-cw[i];
      }
      if(den>0)scores.push(1000*sum/den);
    }
    scores.sort((a,b)=>a-b);
    return scores.length?[Q.quantile(scores,.025),Q.quantile(scores,.975)]:null;
  }
  Q.records={read,download,interval};
})();
