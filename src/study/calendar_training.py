"""Re-estimate a full sequence experiment on each historical development window.

This module has no scoring path and cannot load the evaluation month. The cost of
adapting to a new regime includes training the tokenizer and frozen-shape control.
"""

from __future__ import annotations
from pathlib import Path
import sys, time, argparse, math

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from engine.market import BASE, save
from engine.codec import assign
from exp.window import PERIODS, PATH, date, calendar
from language.tape import prepare, labels
from language.lexicon import Lexicon, standard, network, project, centroids, dictionary
from language.stream import LENGTH, WARM, prepare_market, chunks

ARMS = ("word", "base", "raw", "raw_word", "shape", "soft", "candle")
SEEDS = (47, 131, 509)


def folder(period):
    return PATH / period / "sequence"


def development(period, symbol):
    b, t, u = calendar(symbol, period, train=True)
    x, k, a, c = prepare(b, t, u)
    return dict(x=x, k=k, a=a, c=c, t=t)


def codebook(period, device="cpu"):
    path = folder(period) / "lexicon.npz"
    if path.exists():
        return Lexicon(path)
    start, close = date(period, -3), date(period, -2)
    x = []
    k = []
    y = []
    stats = []
    for sym in BASE:
        d = development(period, sym)
        ix = np.flatnonzero((d["t"] >= start) & (d["t"] + 3900 <= close))
        x.append(d["x"][ix])
        k.append(d["k"][ix])
        target, names, w = labels(d["a"], ix)
        y.append(target)
        stats.append(np.column_stack([d["c"][ix], d["a"][ix]]))
    x, k, y, s = map(np.vstack, (x, k, y, stats))
    mu, sd = standard(x)
    mk, sk = standard(k)
    del k
    x = ((x - mu) / sd).clip(-5, 5)
    net = network(x, y, w, device=device)
    z = project(x, net)
    center, scale = standard(z)
    factor = (np.sqrt(w / w.mean()) / scale.clip(0.045)).astype("f")
    z = (z - center) * factor
    book = centroids(z)
    ids = assign(z, book)
    profile = book / factor + center
    rank = np.argsort(profile[:, names.index("amplitude12>1.3")])
    n = np.bincount(ids, minlength=len(book))
    save(
        path,
        **net,
        **dictionary(s),
        book=book[rank],
        profile=profile[rank],
        examples=n[rank],
        xmean=mu,
        xsd=sd,
        kmean=mk,
        ksd=sk,
        center=center,
        factor=factor,
        shape=centroids(x),
        fields=np.array(names),
        multiplier=w,
    )
    print("book", period, len(y), int(n.min()), int(n.max()), flush=True)
    return Lexicon(path)


def training(period, lex):
    output = folder(period) / "inputs"
    if (output / "ready").exists():
        return
    output.mkdir(exist_ok=True, parents=True)
    start, stop = date(period, -2), date(period)
    store = {}
    for i, sym in enumerate(BASE):
        d = development(period, sym)
        t = d["t"]
        ix = np.searchsorted(t, start)
        end = np.searchsorted(t, stop - 3900, side="right")
        seg = slice(ix - LENGTH + 1, end + 1)
        z = prepare_market(d, lex)
        if t[ix] != start or t[end - 1] + 3900 > stop:
            raise ValueError("bad fold")
        for field, v in z.items():
            a = v[seg]
            if field not in store:
                store[field] = np.lib.format.open_memmap(
                    output / f"{field}.npy", mode="w+", dtype=a.dtype, shape=(len(BASE), *a.shape)
                )
            store[field][i] = a
    for a in store.values():
        a.flush()
    (output / "ready").write_text(" ".join(BASE))


def tensors(period, device):
    import torch

    source = folder(period) / "inputs"
    stamps = np.load(source / "time.npy")
    data = {}
    for k in ("ids", "ac", "cal", "x", "k", "z", "y"):
        x = np.load(source / f"{k}.npy", mmap_mode="r")
        data[k] = torch.tensor(
            x.reshape(-1, *x.shape[2:]), device=device, dtype=torch.long if k == "ids" else None
        )
    return stamps, data


def fit(period, seed, arm, lex, times, data, device):
    import torch
    from language.model import Model, inputs

    file = folder(period) / f"{arm}-{seed}.pt"
    if file.exists():
        return
    t = time.perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Model(lex, arm).to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0025, weight_decay=0.025, betas=(0.9, 0.97), fused=device == "cuda"
    )
    lag = torch.arange(LENGTH, device=device)
    keys = inputs(arm)
    for ep in range(8):
        mini = torch.as_tensor(chunks(times, rng), device=device).split(32)
        for j, index in enumerate(mini):
            pos = (ep + j / len(mini)) / 8.0
            opt.param_groups[0]["lr"] = (
                0.0025 * min(1.0, (pos + 0.003) / 0.06) * (0.08 + 0.46 * (1.0 + math.cos(pos * math.pi)))
            )
            rows = index[:, None] + lag
            d = {k: data[k][rows] for k in keys}
            labels = data["ids"][rows + 1, :4]
            with torch.autocast(device_type=device, enabled=device == "cuda", dtype=torch.bfloat16):
                loss, parts = net.objective(d, labels, WARM, 1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
    torch.save(
        dict(
            arm=arm,
            seed=seed,
            epochs=8,
            aux=1.0,
            window=period,
            params={k: v.detach().cpu() for k, v in net.state_dict().items()},
        ),
        file,
    )
    print(period, seed, arm, "seconds", round(time.perf_counter() - t, 2), flush=True)


def run(period, device, prep):
    lex = codebook(period, device)
    training(period, lex)
    if not prep:
        times, data = tensors(period, device)
        for seed in SEEDS:
            for arm in ARMS:
                fit(period, seed, arm, lex, times, data, device)
    print("prepared" if prep else "trained", period, flush=True)


if __name__ == "__main__":
    import torch
    from threadpoolctl import threadpool_limits

    opt = argparse.ArgumentParser()
    opt.add_argument("periods", nargs="*")
    opt.add_argument("--device", default="cpu")
    opt.add_argument("--prepare", action="store_true")
    a = opt.parse_args()
    torch.set_num_threads(2)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    with threadpool_limits(2):
        for period in a.periods or PERIODS:
            run(period, a.device, a.prepare)
