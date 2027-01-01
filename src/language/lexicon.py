"""Learn the fourth component from conditional future distributions.

The first three components can be decoded to realized volatility, activity and
the signed displacement of a block. The fourth explains how a similar history
usually evolves. Nothing from the future enters its inference function.
"""

from __future__ import annotations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
import numpy as np
from scipy.special import expit
from engine.market import utc, save, ROOT, SOURCE
from engine.codec import assign
from language.tape import labels, MAG, PACE, NS
from language.dataset import one

DEST = ROOT / "src/language" / "weights"


def examples():
    allx = []
    allk = []
    y = []
    stats = []
    for sym in SOURCE:
        d = one("dev", sym)
        t = d["t"]
        i = np.where((t >= utc("2026-09-01")) & (t + 3900 <= utc("2026-10-01")))[0]
        allx.append(d["x"][i])
        allk.append(d["k"][i])
        v, names, w = labels(d["a"], i)
        y.append(v.astype("u1"))
        stats.append(np.column_stack([d["c"][i], d["a"][i]]))
    return np.vstack(allx), np.vstack(allk), np.vstack(y), np.vstack(stats), names, w


def standard(x):
    return x.mean(0, dtype="d").astype("f"), x.std(0, dtype="d").clip(0.02).astype("f")


def network(x, y, w, seed=302, device="cpu"):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(seed)
    schedule = [0.0035, 0.003, 0.002, 0.001, 0.0005]
    model = nn.Sequential(
        nn.Linear(x.shape[1], 96),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(96, 48),
        nn.SiLU(),
        nn.Dropout(0.08),
        nn.Linear(48, y.shape[1]),
    ).to(device)
    data, target, weights = [
        torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x, y, w / w.sum())
    ]
    opt = torch.optim.AdamW(model.parameters(), lr=schedule[0], weight_decay=0.025)
    for ep, rate in enumerate(schedule):
        opt.param_groups[0]["lr"] = rate
        losses = []
        for i in torch.randperm(len(x), device=device).split(1024):
            logits = model(data[i])
            loss = (
                (F.binary_cross_entropy_with_logits(logits, target[i], reduction="none") * weights)
                .sum(1)
                .mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        print("encoder", ep + 1, float(torch.stack(losses).mean()), flush=True)
    return {k.replace(".", "_"): p.detach().cpu().numpy() for k, p in model.named_parameters()}


def project(x, d):
    for j in (0, 3, 6):
        x = x @ d[f"{j}_weight"].T + d[f"{j}_bias"]
        if j < 6:
            x = x * expit(x)
    return expit(x)


def centroids(x, random_state=802):
    from sklearn.cluster import MiniBatchKMeans

    km = MiniBatchKMeans(
        n_clusters=NS[3],
        n_init=4,
        max_iter=150,
        batch_size=4096,
        random_state=random_state,
        reassignment_ratio=0.001,
    ).fit(x)
    c = km.cluster_centers_.astype("d")
    for _ in range(5):
        code = assign(x, c)
        obs = np.zeros_like(c)
        np.add.at(obs, code, x)
        count = np.bincount(code, minlength=len(c))
        c = np.where(count[:, None] > 0, obs / count.clip(1)[:, None], c)
    return c


def dictionary(a):
    # The open-ended bins are empirical. No future test samples can enter the decoder.
    i, p, d, v, _, r, n = a[:, :7].T
    frac = np.arange(0.5, 64) / 64

    def values(code, raw, nclasses, centers):
        table = []
        for k in range(nclasses):
            sample = raw[code == k]
            vals = np.quantile(sample, frac) if len(sample) else np.full(len(frac), centers[k])
            table.append(vals)
        return np.array(table)

    amp0 = np.r_[0.0, MAG[0] / 2.0, np.sqrt(MAG[1:] * MAG[:-1]), MAG[-1] * 1.2]
    pace0 = np.r_[0.0, PACE[0] / 2.0, np.sqrt(PACE[1:] * PACE[:-1]), PACE[-1] * 1.5]
    dir0 = np.tile([-1.6, -0.87, -0.30, 0, 0.30, 0.87, 1.6], 2)
    return dict(
        amp=values(i, v, 48, amp0),
        tempo=values(p, n, 16, pace0),
        body=values(d, r / np.maximum(v, 1e-6), 14, dir0),
    )


def learn(device="cpu"):
    x, k, y, a, labels_, w = examples()
    print("split", len(x), x.shape[1], y.shape[1], flush=True)
    mu, sd = standard(x)
    mk, sk = standard(k)
    del k
    x = ((x - mu) / sd).clip(-5.0, 5.0)
    net = network(x, y, w, device=device)
    out = project(x, net)
    center, scale = standard(out)
    # Normalize each supervised channel before applying economic task weights.
    factor = (np.sqrt(w / w.mean()) / scale.clip(0.045)).astype("f")
    vec = (out - center) * factor
    ctr = centroids(vec)
    label = assign(vec, ctr)
    count = np.bincount(label, minlength=NS[3])
    decoded = ctr / factor + center
    order = np.argsort(decoded[:, labels_.index("amplitude12>1.3")])
    unsup = centroids(x)
    tab = dictionary(a)
    file = DEST / "lexicon.npz"
    save(
        file,
        **net,
        **tab,
        xmean=mu,
        xsd=sd,
        kmean=mk,
        ksd=sk,
        center=center,
        factor=factor,
        book=ctr[order],
        examples=count[order],
        profile=decoded[order],
        shape=unsup,
        fields=np.array(labels_),
        multiplier=w,
    )
    print(
        file,
        count[order].tolist(),
        np.round(decoded[order, labels_.index("amplitude12>1.3")][[0, -1]], 3),
        flush=True,
    )


class Lexicon:
    def __init__(self, path=None):
        with np.load(path or DEST / "lexicon.npz") as z:
            self.d = dict(z)
        self.amp = np.sqrt((self.d["amp"] ** 2).mean(1))
        self.rate = self.d["tempo"].mean(1)

    def encode(self, x, k):
        d = self.d
        a = ((x - d["xmean"]) / d["xsd"]).clip(-5, 5)
        b = ((k - d["kmean"]) / d["ksd"]).clip(-5, 5)
        z = ((project(a, d) - d["center"]) * d["factor"]).astype("f")
        code = assign(z, d["book"]).astype("u1")
        fake = assign(a, d["shape"]).astype("u1")
        return a, b, z, code, fake


if __name__ == "__main__":
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(2)
    with threadpool_limits(2):
        learn(sys.argv[1] if len(sys.argv) > 1 else "cpu")
