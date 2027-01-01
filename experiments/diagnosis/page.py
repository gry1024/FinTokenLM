"""Build the retrospective replay without a server or JS dependencies."""
import json,csv
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
records=json.loads((OUT/"audit.json").read_text())
cases=records[:4]
with (OUT/"history.csv").open() as file:
    checks={row["case"]:row for row in csv.DictReader(file)}
for c in cases:
    c["alternative"]={k:float(checks[c["key"]][k]) for k in ("exact_history_q90","direct_q90")}
    c["short"]=next(a["baseline"]["q90"] for a in records[4:] if a["origin"]==c["origin"])
    c["entry"]=next(k for k,s in enumerate(c["steps"]) if k>0 and s["codes"][0]>=c["steps"][c["peak"]]["codes"][0])
page=(HERE/"reader.html").read_text()
(OUT/"index.html").write_text(page.replace("__AUDIT__",json.dumps(cases,separators=(",",":"),allow_nan=False)))
