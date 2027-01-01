"""Write the browser's paired forecast ledger for the unchanged July readers."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None

from prior.stack.summer import read
from prior.stack.fresh.web import pack, truncate, SCALE


def build():
    meta, z, raw = read.panel()
    p = read.calibrated(meta, z, raw)
    out, weights, _ = read.results(meta, z, p)
    models, pairs = read.score(meta, z, out, weights)
    event = z["y"] > 1
    fields = dict(
        t=z["t"],
        asset=z["asset"],
        event=event.astype("u1"),
        high=(z["previous"] > 1).astype("u1"),
        previous=z["previous"],
        y=z["y"],
        w=z["id_last"],
        s=z["id_shape"],
        r=z["id_ratio"],
        c=z["id_hand"],
    )
    fields.update({"p__" + name: truncate(pred) for name, pred in out.items()})
    data = dict(
        group="summer",
        **meta,
        scale=SCALE,
        columns={name: pack(array) for name, array in fields.items()},
        stats=dict(
            models=models,
            pairs=pairs,
            adjusted=[p for p in pairs if p["main"]],
            events=int(event.sum()),
            scale=SCALE,
        ),
    )
    blob = json.dumps(data, separators=(",", ":"), default=lambda x: x.item(), allow_nan=False)
    target = read.HERE / "web-summer.js"
    target.write_text('globalThis.QData["stack/summer"]=' + blob + ";\n", encoding="utf8")
    print(target.name, meta["n"], "rows", target.stat().st_size, "B")


if __name__ == "__main__":
    build()
