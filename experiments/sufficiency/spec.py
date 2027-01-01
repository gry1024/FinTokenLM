from itertools import permutations
import numpy as np

MODELS = ["IPD", "Kprice", "Kflow", "K", "KV", "old"]
CHANNELS = dict(A=(11, 13), J=(7, 12, 14), F=(9,))


# 5-minute, 15-minute, 30-minute, one hour, in this order.
def columns(indices):
    return (np.arange(4)[:, None] * 16 + np.asarray(indices)[None, :]).ravel()


MASKS = [
    "".join(k for j, k in enumerate(CHANNELS) if bits & (1 << j)) or "KV" for bits in range(8)
]
ORDER = list(permutations(range(3)))
EXTRA = dict(
    IPD=[],
    Kprice=["Kprice"],
    Kflow=["Kflow"],
    K=["bars"],
    KV=["bars", "exact"],
    old=["bars", "exact", "prior"],
)
KNOWN_K = columns([0, 1, 2, 8, 10])
KNOWN_KV = columns([0, 1, 2, 3, 4, 5, 6, 8, 10, 15])
ARMS = MODELS + MASKS[1:] + ["top_" + k for k in MODELS]


SOFT = ["soft_" + k for k in MODELS]
ALL = ARMS + SOFT
