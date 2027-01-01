"""Turn the original forecast caches into portable columnar records, without any fitting."""
from pathlib import Path
import argparse
import base64
import gzip
import json
import os
import sys

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[1]) / _sub)) if (Path(HERE.parents[1]) / _sub).is_dir() else None
from cohort.results import data, V1, SAME
from cohort.panel import periods

GROUPS = ("client", "cohort", "early", "blind")
EQUAL = ("M", "M+D", "M+d", "F", "F+O", "F+o")


def select(context, pool, valid, keys, rename=False):
    if not (np.array_equal(pool["t"], context["t"]) and
            np.array_equal(pool["assets"], context["assets"])):
        raise ValueError("calendar or roster mismatch")
    if "y" in pool and not np.allclose(pool["y"], context["y"], equal_nan=True, atol=1e-5):
        raise ValueError("different realized risk")
    for key in keys:
        arr = pool[key]
        if arr.shape != valid.shape or not np.isfinite(arr[valid]).all():
            raise ValueError("unsettled field " + key)
        if key.startswith("p__"):
            if not np.array_equal(valid, np.isfinite(arr)) or np.any((arr[valid]<0)|(arr[valid]>1)):
                raise ValueError("probabilities or missing mask " + key)
        yield ("ar_" + key if rename and key.startswith("p__") else key), arr[valid]


def month(group, m):
    # The published scores used the context y and previous, including their original precision.
    ctx = data(group, m, "context")
    valid = np.isfinite(ctx["y"])
    i, a = np.nonzero(valid)
    columns = dict(t=ctx["t"][i].astype("<u4"), asset=a.astype("u1"),
                   y=ctx["y"][valid], previous=ctx["previous"][valid])
    for kind, arms in [("v1", V1), ("same", SAME)]:
        keys = ["p__" + k for k in arms]
        keys += ["ipd__" + k for k in (("word", "base") if kind == "v1" else SAME)]
        columns.update(select(ctx, data(group, m, kind), valid, keys))
    ar = [score + "__" + k for score in ("p", "vol_crps", "tail") for k in ("word", "base")]
    columns.update(select(ctx, data(group, m, "ar"), valid, ar, True))
    if group in ("cohort", "early"):
        columns.update(select(ctx, data(group, m, "equal"), valid, ["p__"+k for k in EQUAL]))
    return ctx["assets"].tolist(), ctx["t"], columns


def pack(x):
    if not np.isfinite(x).all():
        raise ValueError("non-finite observation")
    x = x.astype(x.dtype.newbyteorder("<"), copy=False)
    payload = gzip.compress(x.tobytes(), compresslevel=6, mtime=0)
    return dict(dtype=x.dtype.name, bytes=base64.b64encode(payload).decode("ascii"))


def build(group):
    parts, clocks, assets = {}, [], []
    months = ["blind"] if group == "blind" else list(periods(group))
    for m in months:
        roster, t, fields = month(group, m)
        if assets and roster != assets:
            raise ValueError("roster changed")
        assets = roster
        clocks.append(t)
        for k,v in fields.items():
            parts.setdefault(k, []).append(v)
    clock = np.concatenate(clocks).astype("i8")
    arrays = {k:np.concatenate(v) for k,v in parts.items()}
    n = len(arrays["t"])
    if not np.array_equal(np.unique(arrays["t"]), clock) or {len(v) for v in arrays.values()} != {n}:
        raise ValueError("clock or shape mismatch")
    meta = dict(group=group, n=n, assets=assets, hours=len(clock), months=months,
                columns={k:pack(v) for k,v in arrays.items()})
    folder = HERE/"data"
    folder.mkdir(exist_ok=True)
    target = folder/(group+".js")
    body = json.dumps(meta, ensure_ascii=False, allow_nan=False, separators=(",",":"))
    tmp = target.with_suffix(".part")
    tmp.write_text('globalThis.QData["observations/'+group+'"]='+body+';\n', encoding="utf8")
    if tmp.stat().st_size>=48_000_000:
        raise ValueError("single file exceeds limit")
    tmp.replace(target)
    print(group, n, "rows", len(parts), "columns", target.stat().st_size, "bytes", flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", nargs="?", choices=(*GROUPS, "all"), default="all")
    args = cli.parse_args()
    for name in GROUPS if args.group=="all" else (args.group,):
        build(name)
