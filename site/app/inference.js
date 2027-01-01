/* A self-contained WebAssembly worker. Its only inputs are closed five-minute
 * records, three historical units, the cutoff time and the selected weights.
 * It cannot receive the outcome of the hour being forecast. */
(function (root) {
  function create(bundle) {
    "use strict";
    const T = 288, NS = 13, arms = ["word", "base", "raw", "candle", "raw_word"];
    const unpack = text => {
      const binary = atob(text), a = new Uint8Array(binary.length);
      for (let j = 0; j < a.length; j++) a[j] = binary.charCodeAt(j);
      return a;
    };
    const kernel = new WebAssembly.Module(unpack(bundle.wasm));
    const { exports: api } = new WebAssembly.Instance(kernel, {
      env: { expf: Math.exp, logf: Math.log, log1pf: Math.log1p, powf: Math.pow }
    });
    const bytes = key => new Uint8Array(api.memory.buffer, api[key]());
    const f32 = key => new Float32Array(api.memory.buffer, api[key]());
    const view = (key, n) => Array.from(f32(key).subarray(0, n));
    const group = (a, n) => Array.from({ length: a.length / n }, (_, j) =>
      Array.from(a.slice(j * n, (j + 1) * n)));
    bytes("shared").set(unpack(bundle.shared));
    const nets = Object.fromEntries(Object.entries(bundle.nets).map(([k,v]) => [k, v.map(unpack)]));
    const ids = bytes("ids"), level = f32("level"), clock = f32("clock8");
    const x = f32("raw"), k = f32("candle");
    const v = new Float32Array(1), bits = new Uint32Array(v.buffer);

    // Round the two continuous arms to binary16, as in language.stream.features.
    function halve(x) {
      v[0] = Math.abs(x);
      const b = bits[0], exponent = (b >>> 23) - 127;
      if (exponent < -25) return 0;
      const step = Math.pow(2, Math.max(exponent - 10, -24));
      const a = v[0] / step, bottom = Math.floor(a), frac = a - bottom;
      return Math.sign(x) * step * (bottom + +(frac > .5 || (frac === .5 && (bottom & 1))));
    }
    function bucket(z, thresholds) {
      let i = 0;
      while (i < thresholds.length && thresholds[i] < z) i++;
      return i;
    }
    function calendar(t) {
      const a = t % 86400 * (2 * Math.PI / 86400);
      const day = (Math.floor(t / 86400) + 3) % 7;
      return [Math.sin(a), Math.cos(a), Math.sin(a*2), Math.cos(a*2),
        Math.sin(a*3), Math.cos(a*3), +(day >= 5), +(day === 0)];
    }
    // One pass on the last 12 completed blocks gives all 4 rolling windows.
    function features(b, pos, unit, target, shift, minute) {
      const [u, cash, pace] = unit;
      let volume = 0, n = 0, high = 0, m = 0, value = 0, line = 0, flow = 0;
      let span = 0, pressure = 0, close = 0, rev = 0, active = 0, peak = 0, stable = 0;
      for (let i = 1; i <= 12; i++) {
        const h = b[pos+1-i], nn = h[4]/pace, q = h[5]/cash;
        volume += (h[minute ? 3 : 11] / u) ** 2;
        n += nn; high = Math.max(nn, high); value += q;
        m += h[0] / u; line += h[minute ? 2 : 13] / u;
        span += h[1] / u; flow += q * h[6];
        pressure += h[minute ? 8 : 22];
        if (minute) {
          close += h[10]; rev += h[9] / u; active += h[7] / 5; peak += Math.abs(h[6]);
        } else {
          close += h[14] / 20; rev += h[21]; active += h[15] / 20; peak = Math.max(peak, h[12] / u);
        }
        stable += h[3] / u;
        if (i !== 1 && i !== 3 && i !== 6 && i !== 12) continue;
        const vol = Math.sqrt(volume), a = vol / Math.sqrt(i), turn = m / (vol + .1);
        const cnt = Math.log(.1 + n/i), qty = Math.log(.1 + experiments/value/i);
        target.set([cnt, qty, qty - cnt, Math.log(.06+a), Math.asinh(turn), Math.asinh(Math.abs(turn)),
          Math.log((span/i + .1)/(a + .1)), Math.log((line/i + .1)/(a + .1)), flow/Math.max(value, 1e-5),
          pressure/i, high/(n + .1), close/i, minute ? rev/i/(a + .2) : rev/i, active/i,
          minute ? peak/i : peak/(vol+.1), stable/i/(a + .1)], shift);
        shift += 16;
      }
    }
    function encode({t, b, u}, onlyX=false) {
      if (b.length !== T + 12 || !Number.isFinite(t) || u.length !== 3 || u.some(s => !(s > 0)))
        throw Error("需要 25 小时连续行情和 3 个历史尺度");
      for (let j = 0; j < T; j++) {
        const m = b[j+12], vol = m[11] / u[0], count = m[4] / u[2];
        level[j*2] = vol; level[j*2+1] = m[3] / u[0];
        if (onlyX) {
          features(b, j+12, u, x, 64*j, false);
          continue;
        }
        ids[j*4] = vol > 1e-7 ? 1 + bucket(vol,bundle.mag) : 0;
        ids[j*4+1] = count > 0 ? 1 + bucket(count,bundle.pace) : 0;
        ids[j*4+2] = bucket(m[0]/u[0]/Math.max(vol,1e-5),bundle.direction)
                    + (m[12]/u[0] > vol*.65 ? 7 : 0);
        features(b, j+12, u, x, 64*j, false);
        features(b, j+12, u, k, 64*j, true);
      }
      for (let j = 0; j < T+13; j++) clock.set(calendar(t + (j+1-T)*300), j*8);
      if (onlyX) {
        api.continuous();
        for (let i = 0; i < T*64; i++) x[i] = halve(x[i]);
        return {context:null,distances:null};
      }
      api.encode();
      for (let i = 0; i < T*64; i++) { x[i] = halve(x[i]); k[i] = halve(k[i]); }
      return { context: group(ids.slice(0,T*4),4), distances: group(view("nearest", T*32),32) };
    }
    function noise(seed, draws) {
      // Reproducible, shared uniforms for compared arms. The RNG is independent
      // of the one used to seal the field trial. Resampling never changes the ledger.
      let a = seed | 0;
      const p = f32("noise");
      for (let i = 0; i < draws*NS*7; i++) {
        a = a + 0x6d2b79f5 | 0;
        let z = a;
        z = Math.imul(z ^ z >>> 15, z | 1);
        z ^= z + Math.imul(z ^ z >>> 7, z | 61);
        p[i] = (((z ^ z >>> 14) >>> 9) + .5) / 8388608;
      }
    }
    // MT19937. Reproduce the ordering of the public, seeded CPU float draws
    // in torch.rand([13, assets, paths, 7]). Supply a slot for signed replay;
    // only that row is consumed. The rest of the market inputs are unnecessary.
    function torchNoise(seed, draws, batch) {
      const state=new Uint32Array(624), p=f32("noise");
      state[0]=seed>>>0;
      for(let i=1;i<624;i++){
        const r=state[i-1]; state[i]=(Math.imul(1812433253,r^(r>>>30))+i)>>>0;
      }
      let k=624;
      const stride=draws*7;
      for(let j=0;j<NS;j++)for(let b=0;b<batch.size;b++)for(let i=0;i<stride;i++){
        if(k>=624){
          for(let a=0;a<624;a++){
            const h=(state[a]&0x80000000)|(state[(a+1)%624]&0x7fffffff);
            state[a]=state[(a+397)%624]^(h>>>1)^((h&1)?0x9908b0df:0);
          }
          k=0;
        }
        let r=state[k++];
        if(b!==batch.slot)continue;
        r^=r>>>11;r^=(r<<7)&0x9d2c5680;r^=(r<<15)&0xefc60000;r^=r>>>18;
        p[Math.floor(i/7)*NS*7+j*7+i%7]=(r&0xffffff)/16777216;
      }
    }
    function run(key, count, seed, intervention, batch) {
      const arm = arms.indexOf(key), draws = arm < 2 ? count : 0;
      const hold = ids.slice(0,T*4);
      if (intervention && key === "word") {
        for (const [index,id] of intervention) {
          if (index >= 0 && index < T && id >= 0 && id < 32) ids[index*4+3] = id;
        }
      }
      const next = Array(48).fill(0), params = [], seq = [], val = [];
      for (let r = 0; r < nets[key].length; r++) {
        bytes("parameters").set(nets[key][r]);
        if (draws) (batch?torchNoise:noise)(seed + bundle.seed[r], draws, batch);
        if (api.forecast(arm,draws) < 0) throw Error("超出可生成的样本数");
        params.push(view("theta",5));
        const z = view("nextI",48);
        z.forEach((v,j) => { next[j] += v/nets[key].length; });
        if (draws) {
          seq.push(...group(bytes("sequence").slice(0,draws*NS*4),NS*4).map(row=>group(row,4)));
          val.push(...group(view("decoded",draws*NS*3),NS*3).map(row=>group(row,3)));
        }
      }
      ids.set(hold);
      const survive = r => {
        const v = Math.log(Math.max(1e-6,r) * bundle.gate);
        return params.reduce((s,[a,b,c,d,w]) =>
          s + (1-w)/(1+Math.exp((v-a)/b)) + w/(1+Math.exp((v-c)/d)),0) / params.length;
      };
      const curve = bundle.grid.map(survive); curve[curve.length-1] = 0;
      return { p: survive(1), next, params, curve, seq, val };
    }
    function symbols({t,tokens}) {
      const useW=tokens[0]?.length===4, n=useW?4:3;
      if(tokens.length!==T || !Number.isInteger(t) || t%300!==0) throw Error("需要 288 个连续时点和五分钟起报时间");
      for(let j=0;j<T;j++){
        const row=tokens[j];
        if(row.length!==n || !row.every((x,k)=>Number.isInteger(x)&&x>=0&&x<[48,16,14,32][k])) throw Error("分量越界");
        ids.set(useW?row:[...row,0],j*4);
      }
      for(let j=0;j<T+13;j++) clock.set(calendar(t+(j+1-T)*300),j*8);
      return {context:tokens,distances:null};
    }
    function forecast(input, setup={}) {
      const start = performance.now();
      const onlyX = setup.onlyX && !input.tokens && setup.arms?.length===1 && setup.arms[0]==="raw";
      const result = input.tokens ? symbols(input) : encode(input,onlyX);
      result.encodeMS = performance.now() - start;
      if (setup.trace && !input.tokens && !onlyX) {
        // The receiver of a .qlm only knows the ID. Recovering the original
        // conditional vector requires the sender's actual trading history.
        const factor = view("factor",66), offset = view("offset",66);
        const centers = group(view("codebook",32*66),66).map(row =>
          row.map((x,j) => x/factor[j]+offset[j]));
        result.trace = {factor, centers, profiles:group(view("posterior",T*66),66)};
      }
      result.arms = {};
      const candidates = input.tokens ? (input.tokens[0].length===4 ? ["word","base"] : ["base"]):arms;
      for (const arm of setup.arms || candidates) {
        if(!candidates.includes(arm) || !nets[arm]) throw Error("当前文件不含该模型需要的输入");
        const when = performance.now();
        const n = setup.sampleBase || arm === "word" ? setup.draws ?? 128 : 0;
        result.arms[arm] = run(arm, n, setup.seed ?? input.t, setup.override, setup.batch);
        result.arms[arm].ms = performance.now() - when;
      }
      result.ms = performance.now() - start;
      result.batch = setup.batch || null;
      result.seed = setup.seed ?? input.t;
      return result;
    }
    return { forecast, encode, run };
  }
  function worker(bundle, {once=false}={}) {
    const code = `const create=(${create.toString()});
let runtime;
onmessage = ({data:m}) => {
  try {
    if (m.bundle) {runtime = create(m.bundle); postMessage({ready:true}); return;}
    const result = runtime.forecast(m.input, m.setup);
    postMessage({id:m.id,result});
  } catch(e) {postMessage({id:m.id,error:e.message});}
};`;
    const url = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
    const w = new Worker(url);
    let id = 0;
    const pending = new Map();
    w.onmessage = ({data:d}) => {
      if (d.ready) { URL.revokeObjectURL(url); return; }
      if (d.id == null) return fail(d.error);
      const task = pending.get(d.id);
      pending.delete(d.id);
      if(once)w.terminate();
      if (task) d.error ? task.reject(new Error(d.error)) : task.resolve(d.result);
    };
    function fail(message) {
      for (const task of pending.values()) task.reject(Error(message));
      pending.clear();
      if(once)w.terminate();
    }
    w.onerror = e => fail(e.message);
    w.postMessage({bundle});
    return (input,setup) => new Promise((resolve,reject) => {
      pending.set(++id,{resolve,reject}); w.postMessage({id,input,setup});
    });
  }
  root.QInfer = { create, worker };
})(globalThis);

