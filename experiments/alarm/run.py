"""Read the two pre-specified panels and write the operations report tables."""
import os
os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
from pathlib import Path
from collections import defaultdict
import csv
from cards import cooldown, examples, substitutions, tail, crowding, log_calls
import json
from panels import GROUPS,read
from scoring import from_rows, history, policies, split, compare

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"data/results"


def main():
    tables=defaultdict(list)
    cards=[]
    for sample in GROUPS:
        print(sample,flush=True)
        d=from_rows(read(sample))
        report=history(d)
        print(report,flush=True)
        policies_all,primary,_=policies(d)
        overall,parts=split(d)
        effects,days,months=compare(d,primary,7 if sample=="history" else 3)
        cards.extend(dict(sample=sample,**row) for row in examples(d,primary))
        for key,rows in dict(cooldown=cooldown(d,primary),hybrids=substitutions(d,primary),severe=tail(d,primary),
                crowd=[crowding(d)],log=log_calls(d,primary),coverage=[report],decisions=policies_all,
                brier=overall,brier_gain=parts,effects=effects,daily=days,monthly=months).items():
            tables[key].extend(dict(sample=sample,**r) for r in rows)
        print(effects[0],flush=True)
        del primary,d
    OUT.mkdir(exist_ok=True)
    (OUT/'cases.json').write_text(json.dumps(dict(version=1,cases=cards),allow_nan=False,separators=(',',':'))+'\n',encoding='utf8')
    for k,v in tables.items():
        with (OUT/(k+".csv")).open("w",encoding="utf8",newline="") as f:
            fields=list(dict.fromkeys(name for r in v for name in r))
            w=csv.DictWriter(f,fieldnames=fields)
            w.writeheader();w.writerows(v)


if __name__=="__main__":
    main()
