"""Small NumPy-only issuer/settler. Order rows chronologically before calling."""
from __future__ import annotations
import numpy as np


def issue(probability, threshold=.20, previous_probability=None):
    """Issue a status at t. A history-free first notification has unknown freshness."""
    p=np.asarray(probability,float)
    active=p>=threshold
    fresh=None if previous_probability is None else active & (np.asarray(previous_probability,float)<threshold)
    return dict(active=active, fresh=fresh, expected_count=p.sum(axis=-1),
                threshold=threshold, probability=p)


def reconcile(record, realized_ratio, previous_ratio=None):
    """Finalize only after the observed window ends at t+65 minutes."""
    y=np.asarray(realized_ratio)>1.
    on=record['active']
    th=record['threshold']
    onset=None if previous_ratio is None else y & (np.asarray(previous_ratio)<=1.)
    fresh=record['fresh']
    return dict(event=y,hit=on&y,miss=~on&y,false=on&~y,
                excess=np.maximum(np.asarray(realized_ratio)-1.,0.),
                score=th*(on&~y)+(1-th)*(~on&y),
                count=y.sum(axis=-1),onset=onset,
                covered_onset=None if onset is None else on&onset,
                new_onset=None if onset is None or fresh is None else fresh&onset)
