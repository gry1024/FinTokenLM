"""Compare PyTorch's original live Tensor outputs with offline CPU/WebAssembly.

The browser only receives the observed prefix. Check the entire recurrent
sequence, since a correct first-step intensity does not validate later heads.
"""

from __future__ import annotations
from pathlib import Path
import argparse, sys, subprocess, json, tempfile, base64

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from study.record import Observation, Trial
from engine.market import ROOT, blocks
from study.stats import write
from tape import pack, FEATURE

JS = """
const fs = require("fs");
require("./site/app/inference.js");require("./site/app/packet.js");
require("./site/data/model.js");
const r = QInfer.create(QModel), receiver=QInfer.create(QModel);
let result=[];
for(const line of fs.readFileSync(process.argv[1],"utf8").trim().split("\\n")) {
  const {input,asset}=JSON.parse(line);
  const out = r.forecast(input,{draws:0});
  const bytes=QPacket.pack({...input,asset,tokens:out.context});
  const q=QPacket.unpack(bytes);
  const recalculated=receiver.forecast(q,{draws:128,batch:QPacket.batch(asset),sampleBase:true});
  const arms={};
  for(const [k,v] of Object.entries(recalculated.arms)){
    const totals=v.val.map(path=>{
      const values=path.slice(1);
      return [Math.hypot(...values.map(r=>r[0])),values.reduce((s,r)=>s+r[1],0),
              values.reduce((s,r)=>s+r[2],0)/12];
    });
    const first=v.seq.filter((p,j)=>(j%128)<8);
    arms[k]={totals,first,ms:v.ms,curve:v.curve};
  }
  result.push({ids:out.context,ms:out.ms,encode:out.encodeMS,bytes:Buffer.from(bytes).toString("base64"),
    arms:Object.fromEntries(Object.entries(out.arms).map(([k,v])=>[k,[v.curve,v.next,v.ms]])),receiver:arms});
}
console.log(JSON.stringify(result));
"""


def check(folder, origins, assets):
    ob = Observation(folder)
    tr = Trial(ob, "language")
    stamps = tr.valid
    times = [stamps[i] for i in np.linspace(0, len(stamps) - 1, min(origins, len(stamps)), dtype=int)]
    if FEATURE in stamps and FEATURE not in times:
        times.append(FEATURE)
    times = sorted(times)
    tasks = []
    baseline = []
    for t in times:
        saved = tr.data(t)
        g = ob.cells(t - 90000, t)
        jj = np.linspace(0, len(ob.names) - 1, min(assets, len(ob.names)), dtype=int).tolist()
        if t == FEATURE and ob.names.index("ATOM") not in jj:
            jj.append(ob.names.index("ATOM"))
        for j in sorted(jj):
            b, stamp = blocks(g[j])
            tasks.append(dict(input=dict(t=t, b=b.tolist(), u=ob.scales[j].tolist()), asset=ob.names[j]))
            baseline.append((saved, j))
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "inputs.ndjson"
        data.write_text("".join(json.dumps(x) + "\n" for x in tasks))
        result = json.loads(subprocess.check_output(["node", "-e", JS, str(data)], cwd=ROOT))
    n = ids = byte_misses = 0
    diff = {}
    timing = []
    records = []
    for task, (z, j), run in zip(tasks, baseline, result):
        a = z["context"][j]
        t = task["input"]["t"]
        name = task["asset"]
        errors = int((a != np.array(run["ids"])).any(axis=1).sum())
        expected = pack(t, name, ob.scales[j], a)
        byte_ok = expected == base64.b64decode(run["bytes"])
        byte_misses += int(not byte_ok)
        ids += errors
        n += len(a)
        for k, (curve, nxt, ms) in run["arms"].items():
            for key, delta in ((k, z[k][j] - curve), (k + "_next_i", z[k + "_next_i"][j] - nxt)):
                diff[key] = max(diff.get(key, 0), float(abs(delta).max()))
        runs = run["receiver"]
        timing.append([run["encode"], run["ms"], runs["word"]["ms"], runs["base"]["ms"]])
        for k, v in runs.items():
            delta = np.abs(z[k + "_ar_samples"][j] - v["totals"])
            change = int((delta.max(1) >= 1e-4).sum())
            word_errors = (
                None if k == "base" else int(np.any(z["branches"][j] != v["first"], axis=-1).sum())
            )
            records.append(
                dict(
                    t=t,
                    asset=name,
                    arm=k,
                    packet_matched=byte_ok,
                    errors=errors,
                    max_curve_error=float(np.abs(z[k][j] - v["curve"]).max()),
                    changed_summary=change,
                    changed_symbols=word_errors,
                    changed_events=int(
                        np.sum(
                            (z[k + "_ar_samples"][j, :, 0] > ob.gates[j] / ob.scales[j, 0])
                            != (np.array(v["totals"])[:, 0] > ob.gates[j] / ob.scales[j, 0])
                        )
                    ),
                )
            )
    return dict(
        t=times,
        n=len(tasks),
        rows=n,
        mismatches=ids,
        packet_mismatches=byte_misses,
        maximum=diff,
        symbols=sum(x["changed_symbols"] or 0 for x in records),
        symbol_positions=len(tasks) * 24 * 13,
        trajectories=len(tasks) * 2 * 384,
        different_summaries=sum(x["changed_summary"] for x in records),
        different_events=sum(x["changed_events"] for x in records),
        columns_ms=["encode", "five_direct", "word_rollout", "base_rollout"],
        median_ms=np.median(timing, axis=0),
        times_ms=timing,
        records=records,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--origins", type=int, default=3)
    p.add_argument("--assets", type=int, default=5)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = check(ROOT / "data/live", args.origins, args.assets)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("records", "times_ms")},
            indent=1,
            default=lambda x: x.tolist(),
        )
    )
    if args.out:
        write(args.out, result)
