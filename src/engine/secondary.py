"""Secondary experiment: estimate the distribution of the benchmark's errors."""
import numpy as np
from field_words import Engine

class Auxiliary:
    def __init__(self):
        self.engine=Engine()
    def snapshot(self,tape,units):
        raw=dict(self.engine.snapshot(tape,units))
        if list(raw.pop("assets"))!=sorted(tape):raise ValueError("auxiliary market order")
        return {k:np.asarray(v,dtype=("u1" if k=="error_ids" else "<f4")) for k,v in raw.items()}

