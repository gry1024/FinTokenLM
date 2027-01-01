"""The December sender cohort, kept apart from the unseen recipients.

Use the identical two public sources on both sides of the transmission. Old
forecasts and the training sample are not changed by this reconstruction.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from exp.source import build
from engine.market import BASE

if __name__=='__main__':
    build(BASE,[f"2026-12-{i:02d}" for i in range(1,31)],'senders',n=4)

