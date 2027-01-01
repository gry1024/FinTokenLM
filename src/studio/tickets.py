"""Bundle the independent workstation's self-contained settlement examples."""

from __future__ import annotations
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from studio.archive import emit
from studio.report import explain


if __name__ == "__main__":
    directory = Path(__file__).resolve().parents[2] / "samples" / "receipts"
    preview = json.loads((directory / "ASTR-issued.json").read_text())
    data = {}
    for p in sorted(directory.glob("ASTR-1*.json")):
        ticket = json.loads(p.read_text())
        info = ticket["info"]
        if info["t"] == preview["info"]["t"]:
            if any(preview[k] != ticket[k] for k in ("info", "pred", "past_15s")):
                raise ValueError("settlement does not match original forecast")
        explain(p, recompute=True)
        data[info["t"]] = ticket
    print("receipts", len(data), emit("receipts", data))

    bands = directory.parent / "bands"
    signed = json.loads((bands / "issued.json").read_bytes())
    closed = json.loads((bands / "closed.json").read_bytes())
    if any(signed[k] != closed[k] for k in ("info", "pred", "past_15s")):
        raise ValueError("BTC settlement changed the signed observation")
    explain(bands / "closed.json", recompute=True)
    print("BTC bands", emit("btc-band-ticket", {closed["info"]["t"]: closed}))
