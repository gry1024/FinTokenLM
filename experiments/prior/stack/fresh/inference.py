"""Read frozen direct heads on CPU, reusing per-token first-layer projections.

Each prediction attends inside a fresh 288-token window. The second block needs
only its final query. No outcome or next token is passed to either block.
"""

from pathlib import Path
import argparse
import os
import sys
import time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[3]) / _sub)) if (Path(HERE.parents[3]) / _sub).is_dir() else None
import numpy as np
import torch
from torch.nn import functional as F
from cohort import panel
from context.levels import infer
from engine.codec import predicted_cdf
from language.model import Model, mix
from language.stream import LENGTH, WARM, features
from language.tape import prepare
from study.calendar_training import SEEDS

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ARMS = ("raw", "base", "ratio")


def readers(source, m, lex, specs):
    home = panel.home(source)
    for arm in ARMS:
        models = []
        for seed in SEEDS:
            if arm == "ratio":
                net = Model(lex, "word")
                net.extra = "permute"
                path = home / "same_price" / m / f"ratio-{seed}.pt"
            else:
                net = Model(lex, arm)
                path = home / "walk" / m / "sequence" / f"{arm}-{seed}.pt"
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["params"])
            if arm == "ratio":
                assert np.array_equal(net.book.numpy(), specs["ratio"]["book"].astype("f"))
            models.append(net.eval())
        yield arm, models


def history(tape, ix, lex, specs):
    b, t, u = tape
    sub = slice(ix[0] - (LENGTH-1) - WARM, ix[-1]+1)
    x, k, a, c = prepare(b[sub], t[sub], u)
    d = features(dict(t=t[sub], x=x, k=k, a=a, c=c), lex)
    assert len(d["time"]) - WARM == LENGTH + 12 * (len(ix)-1)
    assert np.array_equal(d["time"][WARM+LENGTH-1::12], t[ix])
    z = {k:torch.as_tensor(d[k][WARM:]) for k in ("x", "ids", "cal", "ac")}
    z["stale"] = torch.as_tensor(infer(specs["ratio"], x[WARM:])[0], dtype=torch.long)
    z["ids"] = z["ids"].long()
    return z


def rotate(x, net, last=False):
    pos = slice(LENGTH-1 if last else 0, LENGTH)
    sin, cos = net.sine[pos], net.cosine[pos]
    i, j = x.chunk(2, -1)
    return torch.cat((i*cos - j*sin, j*cos + i*sin), -1)


def block(x, packed, net, final):
    layer = net.blocks[int(final)]
    q, k, v = packed.view(len(x), LENGTH, 3, layer.heads, -1).permute(2, 0, 3, 1, 4).unbind()
    if final:
        q, x = q[:, :, -1:], x[:, -1:]
    attn = F.scaled_dot_product_attention(rotate(q, net, final), rotate(k, net), v,
                                          is_causal=not final)
    h = x + layer.proj(attn.transpose(1, 2).reshape(x.shape))
    return h + layer.ff(layer.b(h))


def windows(x):
    return x.unfold(0, LENGTH, 12).movedim(-1, 1)


def fast(net, z, batch):
    ids, cal = z["ids"], z["cal"]
    n = len(cal)
    first = z["x"].float() if net.xkey else cal.new_zeros((n, 64))
    extra = net.book[z["stale"]] if net.extra == "permute" else cal.new_zeros((n, 66))
    h = net.inputs(torch.cat((first, extra, cal), -1))
    if net.ids:
        for j, embed in enumerate(net.prefix):
            h = h + .33 * embed(ids[:, j])
    h = net.in_layer(h)
    a, b = net.blocks
    # The overlapping history shares local input projections, never attention states.
    qkv = windows(a.qkv(a.a(h)))
    values = []
    for u, q in zip(windows(h).split(batch), qkv.split(batch)):
        m = block(u, q, net, False)
        r = block(m, b.qkv(b.a(m)), net, True)
        values.append(net.out(r[:, -1]))
    return torch.cat(values)


def full(net, z, batch):
    windows_by_name = {k:windows(v) for k, v in z.items() if k != "ac"}
    out = []
    for i in range(0, len(windows_by_name["cal"]), batch):
        d = {k:v[i:i+batch] for k, v in windows_by_name.items()}
        h, _ = net.encoder(d)
        out.append(h[:, -1])
    return torch.cat(out)


@torch.inference_mode()
def predict(models, z, batch=16, encoder=fast):
    params = []
    for net in models:
        h = encoder(net, z, batch)
        scale = z["ac"][LENGTH-1::12, net.scale]
        params.append(mix(net.hour(h), scale, True).numpy())
    return predicted_cdf(np.stack(params), grid=np.array([1.]))[:, 0]


def check(source, n, batch):
    """Only old recipient markets. Compare full, optimized, and archived scores."""
    m = panel.periods(source)[0]
    lex, specs = panel.lexicon(source, m), panel.specs(source, m)
    name = panel.test_names(source)[0]
    tape, ix, t = panel.retrieve(source, name, m)
    z = history(tape, ix[:n], lex, specs)
    for k, models in readers(source, m, lex, specs):
        file = "same" if k == "ratio" else "v1"
        with np.load(panel.store(source) / m / (file + ".npz")) as archive:
            old = archive["p__" + k][:n, 0]
            assert archive["assets"][0] == name and np.array_equal(archive["t"][:n], t[:n])
        start = time.monotonic()
        p = predict(models, z, batch)
        elapsed = time.monotonic() - start
        orig = predict(models, z, batch, full)
        print(source, m, name, k, len(p), "max error vs original CPU / archive",
              float(abs(p-orig).max()), float(abs(p-old).max()),
              "fast / full, s", round(elapsed, 3), round(time.monotonic()-start-elapsed, 3),
              flush=True)
        np.testing.assert_allclose(p, orig, atol=2.e-6)
        np.testing.assert_allclose(p, old, atol=1.e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("cohort", "early"))
    parser.add_argument("--hours", type=int, default=96)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    check(args.source, args.hours, args.batch)
