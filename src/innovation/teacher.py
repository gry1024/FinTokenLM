"""Conditional-distribution innovations at fixed vocabulary size.

The first head only sees decodable intensity, pace and shape. The second adds
the same history used by the original 32-word encoder. The third may observe
within-block order. Stop gradients from later heads into earlier readers.
"""

from __future__ import annotations
from pathlib import Path
import sys, math

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from scipy.special import expit
from engine.market import ROOT, SOURCE, utc, GATE, save
from engine.codec import assign
from language.tape import rolling, maximum
from language.dataset import one
from language.lexicon import Lexicon, standard, centroids
from innovation.order import PATH

DEST = ROOT / "src/innovation" / "weights"
SEEDS = (307, 607, 967)


def physical(ids, lex):
    v = lex.amp[ids[:, 0]]
    n = lex.rate[ids[:, 1]]
    r = lex.d["body"].mean(1)[ids[:, 2]] * v
    hot = ids[:, 2] >= 7
    data = []
    for k in (1, 3, 12):
        sv = rolling(v * v, k)
        level = np.sqrt(np.maximum(0.0, sv / k))
        rate = rolling(n, k) / k
        s = rolling(r, k) / (np.sqrt(sv.clip(0)) + 0.02)
        data += [
            np.log(0.03 + level),
            np.log(0.03 + maximum(v, k)),
            np.log(0.03 + rate),
            np.log(0.03 + maximum(n, k)),
            np.arcsinh(s),
            np.abs(np.arcsinh(s)),
            rolling(hot, k) / k,
            np.log(0.04 + level) - 0.5 * np.log(0.04 + rate),
        ]
    return np.column_stack(data).astype("f")


def targets(d, ix, lex):
    v, _, r, n, f, j, q = d["a"].astype("d").T
    i, p, h = d["c"].T
    a = np.sqrt((rolling(lex.amp[i] ** 2, 12)[ix] / 12).clip(0))
    b = rolling(lex.rate[p], 12)[ix] / 12
    z = ix + 1
    w = []
    name = []
    y = []

    def bins(k, values, levels, weight):
        for level in levels:
            name.append(f"{k}>{level}")
            y.append(values > level)
            w.append(weight / len(levels))

    bins(
        "I1_ratio",
        (v[z] + 0.05) / (a + 0.05),
        [0.25, 0.45, 0.55, 0.7, 0.82, 0.95, 1.1, 1.3, 1.6, 2.0, 2.7],
        1.0,
    )
    bins("I1", v[z], [0.5, 1.0, 2.0, 4.0], 0.25)
    bins("P1_ratio", (n[z] + 0.10) / (b + 0.10), [0.25, 0.45, 0.7, 0.9, 1.1, 1.4, 2.0, 3.0], 0.72)
    bins("P1", n[z], [0.5, 1.0, 2.0, 4.0], 0.18)
    bins("D1", h[z] % 7, np.arange(6), 0.17)
    bins("peak1", h[z], [6], 0.18)
    valid = ix[:, None] + np.arange(2, 14)
    vol = np.linalg.norm(v[valid], axis=1)
    bins(
        "I12_ratio",
        (vol / math.sqrt(12) + 0.1) / (a + 0.1),
        [0.55, 0.68, 0.78, 0.85, 0.92, 1.0, 1.1, 1.2, 1.3, 1.5, 1.8, 2.4],
        1.35,
    )
    bins("risk", vol / GATE, [0.5, 0.72, 0.90, 1.0, 1.15, 1.4, 2.0], 1.45)
    bins("P12_ratio", (n[valid].mean(1) + 0.1) / (b + 0.1), [0.4, 0.67, 0.90, 1.2, 1.6, 2.2], 0.38)
    bins("peak12", np.max(j[valid], 1) / (vol + 0.1), [0.26, 0.4, 0.6], 0.17)
    bins("D12", r[valid].sum(1) / (vol + 0.1), [-0.75, 0.0, 0.75], 0.15)
    bins("buy12", (f[valid] * q[valid]).sum(1), [0.0], 0.08)
    return np.column_stack(y).astype("u1"), np.array(name), np.array(w, "f")


def part(family, sym, lex):
    d = one(family, sym)
    with np.load(PATH / family / f"{sym}.npz") as z:
        order = z["x"]
    state = physical(d["c"], lex)
    x = ((d["x"] - lex.d["xmean"]) / lex.d["xsd"]).clip(-5, 5)
    return d, np.column_stack([state, x, order]).astype("f")


def training():
    path = PATH / "teacher_train.npz"
    if path.is_file():
        with np.load(path) as z:
            return dict(z)
    lex = Lexicon()
    batch = []
    tags = []
    for s in SOURCE:
        d, x = part("dev", s, lex)
        t = d["t"]
        ix = np.flatnonzero((t >= utc("2026-09-01")) & (t + 3900 <= utc("2026-10-01")))
        y, keys, w = targets(d, ix, lex)
        batch.append(x[ix])
        tags.append(y)
    x = np.vstack(batch)
    del batch
    mu, sd = standard(x)
    data = dict(x=((x - mu) / sd).clip(-5, 5), mu=mu, sd=sd, y=np.vstack(tags), names=keys, w=w)
    save(path, **data)
    return data


def train(d, seed, device):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(seed)
    sizes = [24, 88, 152]

    def head(k):
        return nn.Sequential(
            nn.Linear(k, 96),
            nn.SiLU(),
            nn.Dropout(0.16),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(48, 66),
        )

    heads = nn.ModuleList([head(n) for n in sizes]).to(device)
    x, y, w = [torch.as_tensor(d[k], device=device, dtype=torch.float32) for k in ("x", "y", "w")]
    w = w / w.sum()
    opt = torch.optim.AdamW(heads.parameters(), lr=0.0035, weight_decay=0.035)
    for k, alpha in enumerate([0.0035, 0.003, 0.0025, 0.002, 0.001, 0.0005]):
        total = []
        for g in opt.param_groups:
            g["lr"] = alpha
        for ix in torch.randperm(len(x), device=device).split(1024):
            inp = x[ix]
            target = y[ix]
            cost = []
            prev = target.new_zeros(target.shape)
            for net, end in zip(heads, sizes):
                u = net(inp[:, :end])
                z = prev + u
                cost.append(
                    (F.binary_cross_entropy_with_logits(z, target, reduction="none") * w).sum(1).mean()
                )
                prev = z.detach()
            loss = sum(cost)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total.append(torch.stack(cost).detach())
        print("delta", seed, k, np.round(torch.stack(total).mean(0).cpu().numpy(), 6), flush=True)
    return {
        f"s{seed}_" + name.replace(".", "_"): p.detach().cpu().numpy()
        for name, p in heads.named_parameters()
    }


def distributions(x, nets):
    out = []
    for seed in SEEDS:
        z = 0
        piece = []
        for level, size in enumerate((24, 88, 152)):
            a = x[:, :size]
            for j in (0, 3, 6):
                key = f"s{seed}_{level}_{j}_"
                a = a @ nets[key + "weight"].T + nets[key + "bias"]
                if j < 6:
                    a = a * expit(a)
            z = z + a
            piece.append(expit(z))
        if not out:
            out = piece
        else:
            for j, p in enumerate(piece):
                out[j] += p
    return tuple(p / len(SEEDS) for p in out)


def vectors(laws):
    a, b, c = laws
    return dict(delta=b - a, path=c - a, order=c - b, rich=c)


def fitbooks(d, nets):
    out = distributions(d["x"], nets)
    metric = np.sqrt(d["w"] / d["w"].mean()).astype("f")
    maps = {}
    for key, vec in vectors(out).items():
        mu, sd = standard(vec)
        factor = metric / sd.clip(0.03)
        normalized = (vec - mu) * factor
        centers = centroids(normalized, random_state=103)
        rank = np.argsort(centers[:, list(d["names"]).index("risk>1.0")])
        centers = centers[rank].astype("f")
        ids = assign(normalized, centers)
        n = np.bincount(ids, minlength=32)
        quality = 1.0 - np.mean((normalized - centers[ids]) ** 2) / np.mean(normalized**2)
        maps.update({key + "_" + k: v for k, v in dict(mu=mu, factor=factor, book=centers, n=n).items()})
        print(
            "dictionary", key, "ratio", round(float(quality), 5), "counts", n.min(), n.max(), flush=True
        )
    return maps


def run(device="cpu"):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(2)
    with threadpool_limits(2):
        d = training()
        print("train", d["x"].shape, d["y"].shape, flush=True)
        nets = {}
        for seed in SEEDS:
            f = PATH / f"teacher-{seed}.npz"
            if not f.exists():
                save(f, **train(d, seed, device))
            with np.load(f) as z:
                nets.update(dict(z))
        books = fitbooks(d, nets)
        save(DEST / "innovation.npz", **{k: d[k] for k in ("mu", "sd", "w", "names")}, **nets, **books)


class Innovation:
    def __init__(self, path=None):
        with np.load(path or DEST / "innovation.npz") as z:
            self.spec = dict(z)

    def encode(self, x):
        d = self.spec
        x = ((x - d["mu"]) / d["sd"]).clip(-5, 5)
        out = distributions(x, d)
        result = {}
        for key, v in vectors(out).items():
            f = (v - d[key + "_mu"]) * d[key + "_factor"]
            ids = assign(f, d[key + "_book"]).astype("u1")
            result[key] = ids
            result[key + "_soft"] = f
        result["U"] = x[:, -64:]
        return result


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] == "cache":
        data = training()
        print(data["x"].shape, data["y"].shape)
    else:
        run(sys.argv[1] if len(sys.argv) > 1 else "cpu")
