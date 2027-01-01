"""Post-score diagnostics only. No model changes, fits or extra data."""
from pathlib import Path
import argparse
import json
import numpy as np
from protocol import CAPACITIES,ROOT


def describe(file):
    with np.load(file,allow_pickle=False) as z:
        d=z['duration'].astype(int)
        y=z['level']>1
        final=d[:,:,-1]
        last={'short':final<20,'equal':final==20,'long':final>20}
        out=dict(min_duration=int(15*d.min()),max_duration=int(15*d.max()),
                 avg_duration=(15*d.mean((0,1))).tolist(),slices={})
        for leaves in CAPACITIES:
            fixed=z[f'clock_{leaves}']
            event=z[f'variance_{leaves}']
            cost=(event-y)**2-(fixed-y)**2
            sub={}
            for name,mask in last.items():
                sub[name]=dict(n=int(mask.sum()),share=mask.mean(),event_rate=y[mask].mean(),
                    mean_delta=cost[mask].mean(),contribution=cost[mask].sum()/cost.size,
                    fixed_p=fixed[mask].mean(),variance_p=event[mask].mean())
            change=dict(positive=cost[y].sum()/cost.size,negative=cost[~y].sum()/cost.size,
                total=cost.mean(),new_hits=int(((event>=.2)&(fixed<.2)&y).sum()),
                lost_hits=int(((event<.2)&(fixed>=.2)&y).sum()))
            out['slices'][str(leaves)]=dict(attribution=change,by_last=sub)
    return out


if __name__=='__main__':
    cmd=argparse.ArgumentParser()
    cmd.add_argument('folder',nargs='?',type=Path,default=ROOT/'data/results')
    cmd.add_argument('--write',action='store_true')
    args=cmd.parse_args()
    out={g:describe(args.folder/(g+'.npz')) for g in ('new','base')}
    content=json.dumps(out,indent=2)
    if args.write:
        (args.folder/'diagnostics.json').write_text(content)
    for name,x in out.items():
        print(name,x['avg_duration'])
        for k,s in x['slices'].items():
            print(k,s['attribution'])
            print([(g,r['n'],round(r['share'],4),round(r['contribution'],7)) for g,r in s['by_last'].items()])
