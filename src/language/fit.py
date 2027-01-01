"""Fit matching backbones and retain individual predictions at each common forecast origin."""

from __future__ import annotations
from pathlib import Path
import argparse, sys, time, math

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
import torch
from engine.market import GATE, save
from engine.law import survival
from language.stream import load, origins, chunks, LENGTH, WARM, cache, mapping
from language.lexicon import DEST, Lexicon
from language.model import Model, inputs
from language.tape import PATH

SEEDS = (47, 131, 509)


def device_data(season, arm, device):
    d, symbols = load(season, inputs(arm))
    data = {}
    for k, v in d.items():
        if k == "time":
            continue
        val = np.ascontiguousarray(v.reshape(-1, *v.shape[2:]))
        data[k] = torch.tensor(val, device=device, dtype=torch.long if k == "ids" else None)
    if arm == "permute":
        family, assets, _, _ = mapping(season)
        path = cache(family)
        t = np.load(path / "time.npy", mmap_mode="r")
        ix = np.searchsorted(t[0], d["time"][0, :] - 7 * 86400)
        if (ix == 0).any():
            raise ValueError("insufficient history for seven-day control")
        v = np.load(path / "ids.npy", mmap_mode="r")[:, ix, 3]
        data["stale"] = torch.tensor(np.ascontiguousarray(v.ravel()), device=device, dtype=torch.long)
    return d["time"], symbols, data


def info(y, logp, pars):
    p = survival(pars, np.log(GATE))
    sq = ((p - (y[:, 0] > GATE)) ** 2).mean()
    return "Brier %.7f P=%.3f next " % (sq, p.mean()) + np.array2string(-logp.mean(0), precision=4)


@torch.inference_mode()
def predict(net, season, device, period=3600, step=192, given=None):
    times, sym, raw = given if given is not None else device_data(season, net.arm, device)
    net.eval()
    ids = origins(times, period)
    ix = torch.as_tensor(ids, dtype=torch.long, device=device)
    lag = torch.arange(1 - LENGTH, 1, device=device)
    saveparts = []
    for now in ix.split(step):
        rows = now[:, None] + lag
        data = {k: v[rows] for k, v in raw.items() if k not in ("ac", "y")}
        labels = raw["ids"][now + 1, :4]
        h, _ = net.encoder(data)
        predictions, pars = net.read(h[:, -1], raw["ac"][now, net.scale], labels)
        observed = torch.stack(
            [p.gather(-1, labels[:, j, None])[:, 0] for j, p in enumerate(predictions)], -1
        )
        chosen = torch.stack([p.argmax(-1) for p in predictions], dim=-1)
        saveparts.append(torch.cat((observed, chosen.float(), pars), -1))
    val = torch.cat(saveparts).cpu().numpy()
    val = dict(
        t=times[0, ids[: len(ids) // len(sym)]],
        sym=np.array(sym),
        y=raw["y"][ix].cpu().numpy(),
        next=raw["ids"][ix + 1, :4].cpu().numpy().astype("u1"),
        logp=val[:, :4],
        argmax=val[:, 4:8].astype("u1"),
        pars=val[:, 8:],
    )
    return val


def stats(v):
    return info(v["y"], v["logp"], v["pars"])


def stem(arm, seed, weight=1.0):
    return f"{arm}-{seed}" + (f"-w{weight:g}" if weight != 1.0 else "")


def ckpt(arm, season, seed, weight=1.0):
    return (DEST if season == "fit" else PATH / "runs" / season) / (stem(arm, seed, weight) + ".pt")


def read(path, device):
    o = torch.load(path, map_location=device, weights_only=True)
    m = Model(Lexicon(), o["arm"])
    m.load_state_dict(o["params"])
    return m.to(device).eval()


def train(arm, seed, season, epochs, device, batch, aux=1.0, monitor=False, replace=False):
    out = ckpt(arm, season, seed, aux)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file() and not replace:
        print("reuse", out, flush=True)
        return
    beg = time.perf_counter()
    print("start", arm, seed, season, epochs, device, "weight", aux, flush=True)
    torch.manual_seed(seed)
    r = np.random.default_rng(seed)
    net = Model(Lexicon(), arm).to(device)
    times, syms, data = device_data(season, arm, device)
    print(
        "parameters",
        sum(p.numel() for p in net.parameters()),
        "instruments",
        len(syms),
        "per series",
        times.shape,
        flush=True,
    )
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.0024, weight_decay=0.025, betas=(0.9, 0.97), fused=device == "cuda"
    )
    offset = torch.arange(LENGTH, device=device)
    for ep in range(epochs):
        idx = chunks(times, r)
        batches = torch.as_tensor(idx, dtype=torch.long, device=device).split(batch)
        net.train()
        trainloss = []
        for step, i in enumerate(batches):
            pos = (ep + step / len(batches)) / epochs
            rate = (
                0.0025 * min(1.0, (pos + 0.003) / 0.06) * (0.08 + 0.46 * (1.0 + math.cos(pos * math.pi)))
            )
            opt.param_groups[0]["lr"] = rate
            rows = i[:, None] + offset
            d = {k: v[rows] for k, v in data.items()}
            next_ids = data["ids"][rows + 1, :4]
            with torch.autocast(device_type=device, enabled=device == "cuda", dtype=torch.bfloat16):
                loss, parts = net.objective(d, next_ids, WARM, aux)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.5)
            opt.step()
            trainloss.append(parts)
        summary = torch.stack(trainloss).mean(0).cpu().numpy()
        print(
            arm,
            seed,
            ep + 1,
            len(idx),
            "sec",
            round(time.perf_counter() - beg, 2),
            np.round(summary, 4),
            flush=True,
        )
        if monitor and season == "oct" and ep + 1 < epochs:
            val = predict(net, "nov", device, period=6 * 3600)
            print("tracking", ep + 1, stats(val), flush=True)
    torch.save(
        dict(
            arm=arm,
            seed=seed,
            aux=aux,
            epochs=epochs,
            window=season,
            params={k: v.detach().cpu() for k, v in net.state_dict().items()},
        ),
        out,
    )
    del data, opt
    if season == "oct":
        val = predict(net, "nov", device)
        save(out.with_suffix(".npz"), **val)
        print("result", arm, seed, stats(val), round(time.perf_counter() - beg, 2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--aux", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--monitor", action="store_true")
    p.add_argument("--replace", action="store_true")
    p.add_argument("--season", default="oct", choices=["oct", "fit"])
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    for seed in args.seeds:
        for arm in args.arms:
            train(
                arm,
                seed,
                args.season,
                args.epochs,
                args.device,
                args.batch,
                args.aux,
                args.monitor,
                args.replace,
            )


if __name__ == "__main__":
    main()
