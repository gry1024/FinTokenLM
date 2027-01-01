"""Build and evaluate a one-word reader. Only the first stage touches the release table."""

from __future__ import annotations

from pathlib import Path
import sys
import argparse
import base64
import json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None

from proof.read import load, Calendar
from meaning.read import FAMILIES, STEPS, DATA, OFFSETS, GROUPS, losses, reader

UNIT = 10_000
BITS = 5
FIELDS = {"alone": (3,), "past": (4,), "ratio": (5,), "count": (6,)}
EXTRAS = {"mean": (), "base": (0, 1, 2), "word": (0, 1, 2, 3), "shape": (0, 1, 2, 4)}


def quantize(p):
    return np.rint(p * UNIT).astype("<u2")


def table(fit, field):
    # Each query consists of just one code. The other fields are never accessed.
    ix = np.zeros((1 << BITS, 7), "u1")
    ix[:, field] = np.arange(len(ix))
    return quantize(reader(fit, ix, (field,)))


def train():
    with np.load(DATA / "fit-december.npz") as f:
        raw = table(f, 3)
        total = int(f["gram"][0, 0])
        prior = quantize(f["cross"][0] / total)
        freq = f["gram"][0, OFFSETS[3] : OFFSETS[3] + 32].tolist()
        names = f["labels"].tolist()
    words = json.loads((ROOT / "experiments/glossary/words.json").read_bytes())["words"]
    return raw, dict(
        prior=prior.tolist(),
        freq=freq,
        total=total,
        keys=names,
        words=[(w["title"], w["summary"]) for w in words],
    )


def publish():
    raw, product = train()
    blob = raw.tobytes(order="C")
    original = HERE / "W.u16"
    if original.exists():
        if original.read_bytes() != blob:
            raise ValueError("new training results require another vocabulary version")
    else:
        original.write_bytes(blob)
    product["extra"] = json.loads((HERE / "latequery/reader.json").read_text(encoding="utf8"))
    if base64.b64decode(product["extra"]["values"]) != (HERE / "latequery/W.u16").read_bytes():
        raise ValueError("additional receiver is a different version")
    from meaning.clock.portable.verify import update
    aux = HERE / "clock/portable"
    with np.load(aux / "counts.npz") as f:
        top = f["hour"][0]
    short = update(raw, top).tobytes()
    if short != (aux / "W.u16").read_bytes():
        raise ValueError("hourly receiver is a different version")
    product["hour"] = dict(
        values=base64.b64encode(short).decode("ascii"),
        freq=top[:, 0].tolist(),
        total=int(top[:, 0].sum()),
    )
    product["values"] = base64.b64encode(blob).decode("ascii")
    text = json.dumps(product, ensure_ascii=False, separators=(",", ":"))
    template = (HERE / "pocket.tpl").read_text(encoding="utf8")
    packet = (ROOT / "site/app/packet.js").read_text(encoding="utf8")
    result = template.replace("/*__PACKET__*/", packet).replace("/*__READER__*/", text)
    (ROOT / "pocket.html").write_text(result, encoding="utf8")
    print("binary", len(blob), "file", len(result.encode("utf8")))


def evaluate(group):
    release = group == "blind"
    meta, z = load(group)
    clock = Calendar(meta, z, 168)
    with np.load(DATA / ("december.npz" if release else group + ".npz")) as f:
        assert all(np.array_equal(z[k], f[k]) for k in ("t", "asset"))
        x = f["codes"]
        y = np.unpackbits(f["labels"], axis=1, count=66)
    month = z["t"].astype("datetime64[s]").astype("datetime64[M]")
    active = [k for k, (v,) in FIELDS.items() if v < x.shape[1]]
    preds = {k: np.empty((len(y), 3, 5), dtype="f") for k in [*active, *EXTRAS, "profile"]}
    for m in meta["months"]:
        on = np.ones(len(y), bool) if release else month == np.datetime64(m)
        file = DATA / ("fit-december.npz" if release else m + ".npz")
        c, target = x[on], y[on]
        with np.load(file) as f:
            d = dict(f)
        assert d["end"] <= z["t"][on].min()
        for k, store in preds.items():
            if k == "profile":
                p = quantize(d["center"][c[:, 3]])
            elif k in FIELDS:
                col = FIELDS[k][0]
                if release and k == "alone":
                    # Use exactly the 4,224 bytes distributed to recipients.
                    tab = np.frombuffer((HERE / "W.u16").read_bytes(), "<u2").reshape(32, 66)
                else:
                    tab = table(d, col)
                p = tab[c[:, col]]
            else:
                p = quantize(reader(d, c, EXTRAS[k]))
            store[on] = losses(p.astype("d") / UNIT, target)
    mean = {k: v.mean((1, 2), dtype=float) for k, v in preds.items()}
    pairs = {}
    for k, b in [("alone", k) for k in preds if k not in ("alone", "word", "shape")] + [
        ("word", "base"),
        ("word", "alone"),
        ("word", "shape"),
    ]:
        r = clock.paired(mean[k], mean[b])
        ci = r["blocks"]["168"]["percent"]
        print(group, k + "/" + b, round(r["percent"], 4), np.round(ci, 4), r["wins"], r["assets"])
        pairs[k + "/" + b] = r
    metrics = {
        k: dict(average=v.mean(dtype=float), grid=v.mean(0, dtype=float).tolist())
        for k, v in preds.items()
    }
    return dict(
        n=len(x), bincount=np.bincount(x[:, 3], minlength=32).tolist(), metrics=metrics, pairs=pairs
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--publish",
        action="store_true",
        help="export W.u16 and pocket.html using the training statistics only",
    )
    parser.add_argument("--save", action="store_true", help="also write diagnostic scores")
    args = parser.parse_args()
    if args.publish:
        publish()
    else:
        panel = {g: evaluate(g) for g in ["blind", *GROUPS]}
        if args.save:
            out = dict(families=FAMILIES, horizons=STEPS, panels=panel)
            (HERE / "portable.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
