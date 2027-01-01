"""Fixed-backbone test. Replace only the extra code on the *past* tape.

The unmodified ids tensor provides the labels. The model already has a separate
index path ("stale") used in a lag experiment. Here we route today's alternate
code through this path, with a different frozen embedding table per encoder.
"""

from __future__ import annotations
import math, time, argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from engine.market import CACHE, save, GATE
from engine.codec import AT, predicted_cdf
from engine.law import survival
from context.learn import vocab, development, producers, load
from context import levels
from language.fit import device_data, predict, SEEDS
from language.model import Model
from language.tape import raw_features, PATH as LM
from language.stream import WARM, LENGTH, chunks
from study.calendar_training import tensors, PERIODS
from study.calendar_score import tensors as public
from study.evidence import inputs
from study.stats import scores, write, paired, holm
from study.sequence import next_loss

DEST = CACHE / "same_price"
KINDS = ("vol", "risk", "ratio")
MEASURES = ("brier", "ipd", "crps", "tail")


def observations(period, role, device):
    if period == "blind":
        return device_data("fit" if role == "train" else "blind", "word", device)
    if role == "train":
        t, d = tensors(period, device)
        assets = producers(period)
    else:
        t, assets, d = public(period, role, vocab(period), device)
    return t, assets, {k: d[k] for k in ("ac", "ids", "cal", "y")}


def equal_rate(x, specs):
    return {k: levels.infer(specs[k], x)[0] for k in KINDS}


def alternate(period, role, times, assets, specs):
    loc = DEST / period / (role + "-codes.npz")
    if loc.exists():
        with np.load(loc) as z:
            if np.array_equal(z["t"], times) and np.array_equal(z["assets"], assets):
                return {k: z[k] for k in KINDS}
    values = {k: [] for k in KINDS}
    for t, s in zip(times, assets):
        b, stamps, u = development(period, s) if role == "train" else inputs(period, role, s)
        j = np.searchsorted(stamps, t)
        if not np.array_equal(stamps[j], t) or j[0] < 11:
            raise ValueError(f"incomplete causal context {s}")
        x, _ = raw_features(b[j[0] - 11 : j[-1] + 1], u)
        code = equal_rate(x[j - j[0] + 11], specs)
        for k, a in code.items():
            values[k].append(a)
    data = {k: np.concatenate(v) for k, v in values.items()}
    save(loc, t=times, assets=np.array(assets), **data)
    return data


def fit_model(model, seed, times, data, device, loss=None):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0025, weight_decay=0.025, betas=(0.9, 0.97), fused=device == "cuda"
    )
    span = torch.arange(LENGTH, device=device)
    model.train()
    for ep in range(8):
        batches = torch.as_tensor(chunks(times, rng), device=device).split(32)
        for j, idx in enumerate(batches):
            pos = (ep + j / len(batches)) / 8.0
            opt.param_groups[0]["lr"] = (
                0.0025 * min(1.0, (pos + 0.003) / 0.06) * (0.08 + 0.46 * (1.0 + math.cos(pos * math.pi)))
            )
            rows = idx[:, None] + span
            obs = {k: v[rows] for k, v in data.items()}
            labels = data["ids"][rows + 1, :4]
            with torch.autocast(device_type=device, enabled=device == "cuda", dtype=torch.bfloat16):
                if loss is None:
                    value, _ = model.objective(obs, labels, WARM, 1.0)
                else:
                    value, _ = loss(model, obs, labels)
            opt.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
    return model


def model_for(lex, book, seed, device, raw=False):
    torch.manual_seed(seed)
    net = Model(lex, "raw_word" if raw else "word")
    net.extra = "permute"
    net.book.copy_(torch.as_tensor(book, dtype=torch.float32))
    return net.to(device)


def weights(period, key, seed):
    return DEST / period / f"{key}-{seed}.pt"


def model_result(records):
    d = records[0]
    t, assets = d["t"], d["sym"]
    shape = lambda x: x.reshape(len(assets), len(t), -1).transpose(1, 0, 2)
    y = shape(d["y"])[..., 0].astype("d") / GATE
    params = np.stack([r["pars"] for r in records])
    pseed = np.stack([shape(survival(x, np.log(GATE)))[..., 0] for x in params])
    law = shape(predicted_cdf(params))
    metrics = scores(law, y)
    factors = shape(next_loss(np.stack([r["logp"] for r in records])))
    return dict(
        p=law[..., AT],
        seeds=pseed,
        pars=params,
        ipd=factors[..., :3].sum(-1),
        **{k: metrics[k] for k in ("brier", "crps", "tail")},
    ), dict(t=t, assets=assets, y=y)


def run(period, role, device, prepare_only=False):
    dest = DEST / period / f"{role}.npz"
    if role != "train" and dest.exists():
        return
    if role == "train" and all(weights(period, k, i).exists() for k in KINDS for i in SEEDS):
        return
    specs, lex = load(period), vocab(period)
    times, assets, data = observations(period, role, device)
    codes = alternate(period, role, times, assets, specs)
    if prepare_only:
        print("prepared", period, role, times.shape, flush=True)
        return
    out = {}
    for k in KINDS:
        d = dict(data, stale=torch.tensor(codes[k], device=device, dtype=torch.long))
        results = []
        for seed in SEEDS:
            file = weights(period, k, seed)
            if role == "train" and file.exists():
                continue
            model = model_for(lex, specs[k]["book"], seed, device)
            if role == "train":
                start = time.perf_counter()
                fit_model(model, seed, times, d, device)
                torch.save(
                    dict(
                        kind=k,
                        seed=seed,
                        period=period,
                        params={name: w.detach().cpu() for name, w in model.state_dict().items()},
                    ),
                    file,
                )
                print(period, k, seed, "s", round(time.perf_counter() - start, 2), flush=True)
            else:
                model.load_state_dict(torch.load(file, map_location=device, weights_only=True)["params"])
                results.append(predict(model, period, device, given=(times, assets, d)))
        if results:
            m, meta = model_result(results)
            out.update({name + "__" + k: v.astype("f") for name, v in m.items()})
            out.update(meta)
    if out:
        save(dest, **out)
        print("estimated", period, role, len(out["t"]) * len(assets), flush=True)


def reference(period, role):
    if period == "blind":
        with np.load(LM / "score" / "blind.npz") as z:
            t, y, s = z["t"], z["y"], z["symbols"]
            result = {}
            for key in ("word", "base", "raw", "candle"):
                law = predicted_cdf(z[key + "_pars"]).reshape(len(s), len(t), -1).transpose(1, 0, 2)
                vals = scores(law, y)
                vals["ipd"] = z[key + "_ipd"]
                for m in MEASURES:
                    result[m + "__" + key] = vals[m]
            return dict(t=t, y=y, assets=s, **result)
    with np.load(CACHE / "evaluation" / period / (role + "-transformer.npz")) as z:
        return {k: z[k] for k in z.files if k in ("t", "assets", "y") or k.split("__")[0] in MEASURES}


def summarize(part, role):
    months = ["blind"] if part == "blind" else PERIODS
    collect = {}
    for i, period in enumerate(months):
        r = reference(period, role)
        with np.load(DEST / period / f"{role}.npz") as z:
            for k in ["t", "assets", "y"]:
                if not np.array_equal(z[k], r[k]):
                    raise ValueError(f"alignment {period} {role} {k}")
            for m in MEASURES:
                for k in KINDS:
                    r[m + "__" + k] = z[m + "__" + k]
        r["month"] = np.repeat(i, len(r["t"]))
        for k, v in r.items():
            if k != "assets":
                collect.setdefault(k, []).append(v)
    panel = {k: np.concatenate(v) for k, v in collect.items()}
    t, mo = panel["t"], panel["month"]
    out = dict(arms={}, pairs={}, assets=r["assets"], n=panel["y"].size)
    for k in (*KINDS, "word", "base", "raw", "candle"):
        out["arms"][k] = {m: float(panel[m + "__" + k].mean(dtype="d")) for m in MEASURES}
    for m in MEASURES:
        det = {}
        for k in KINDS:
            a, b = panel[m + "__word"], panel[m + "__" + k]
            q = det[k] = paired(a, b, t)
            q["by_month"] = [
                100 * (1 - a[mo == i].mean() / b[mo == i].mean()) for i in range(len(months))
            ]
        for k, v in zip(KINDS, holm([det[k]["blocks"]["168"]["p"] for k in KINDS])):
            q = det[k]
            if m in ("brier", "ipd"):
                q["holm"] = v
            print(
                part,
                role,
                m,
                "W /",
                k,
                "%.4f" % q["percent"],
                np.round(q["blocks"]["168"]["percent"], 3),
                flush=True,
            )
        out["pairs"][m] = det
    write(DEST / f"{part}-{role}.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("periods", nargs="*")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    with threadpool_limits(2):
        if not a.report:
            for period in a.periods or PERIODS + ["blind"]:
                for r in ["train", "client"] if period == "blind" else ["train", "client", "sender"]:
                    run(period, r, a.device, a.prepare)
        if (not a.periods and not a.prepare) or a.report:
            for part, r in (("history", "client"), ("history", "sender"), ("blind", "client")):
                summarize(part, r)
