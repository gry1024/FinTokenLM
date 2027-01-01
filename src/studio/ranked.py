"""Add calibrated terminal intervals at issue time to the fixed workstation.

The older shifts remain reproducible through studio.stream.Stream, with
their original receipts. New sessions store both sets of endpoints.
"""

from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from hashlib import sha256
import json

from engine.market import ROOT
from studio.stream import Stream, Notebook, load


@lru_cache(maxsize=1)
def references():
    folder = ROOT / "src/language/reading"
    data = [(folder / k).read_bytes() for k in ("frozen.json", "peers.json")]
    return tuple(json.loads(z) for z in data), [sha256(z).hexdigest() for z in data]


def endpoint(pack):
    from language.reading import freeze, peers

    tables, versions = references()
    primary = freeze.apply(tables[0], pack)[0]
    other = peers.apply(tables[1], pack)[0]
    return dict(
        **primary,
        raw=other["raw"],
        candle=other["candle"],
        reference=versions,
        cutoff=tables[0]["cutoff"],
    )


class RankedNotebook(Notebook):
    def stage(self, info, data, pred):
        # stage() runs before Stream takes the exchange timestamp, also on restart.
        info["bands"] = endpoint(load(pred))
        super().stage(info, data, pred)


def workstation(folder: Path, limit=0):
    desk = Stream(folder, limit=limit)
    desk.log = RankedNotebook(folder)
    return desk
