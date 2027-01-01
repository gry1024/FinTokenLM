"""Re-calculate the teacher from exactly the tensors visible to the reader.

M = 64 normalized market features and 24 physical descriptors.
F = M plus 64 within-block order features. The three M arms never see the
latter 64 values, even through rounding of a combined feature or normalization.
O = order innovations computed at F, offered as a separate message to M.
Parts of this experiment address the cost of transmitting O. Only F comparisons
can test the inductive value of O once the receiver already sees all features.
"""

from __future__ import annotations
import sys, argparse, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
for _sub in ("src", "data", "experiments"): _p = Path(Path(__file__).resolve().parents[2]) / _sub; sys.path.insert(0, str(_p)) if _p.is_dir() and str(_p) not in sys.path else None
from threadpoolctl import threadpool_limits
import numpy as np
import torch
from torch import nn
from engine.codec import assign
from language.model import Model
from innovation import teacher
from innovation.fit import loss
from study.comparison_train import fit_model
from study.calendar_training import SEEDS
from development.source import folder, load_spec
from development.residual import training_arrays, extra
from cohort.observations import Panel
from cohort.panel import store, lexicon, periods
from cohort.forecast import when_direct
from engine.market import GATE

METHODS = {
    "M": ("M", ""),
    "M+D": ("M", "delta"),
    "M+d": ("M", "delta_soft"),
    "M+O": ("M", "order"),
    "M+o": ("M", "order_soft"),
    "F": ("F", ""),
    "F+O": ("F", "order"),
    "F+o": ("F", "order_soft"),
}


def common(raw, book):
    """All visible channels have already been quantized to the same float16."""
    xn = raw["x"]
    obs = raw["obs"]
    fine = raw["U"]
    data = {k: raw[k] for k in ("cal", "ids", "ac", "y")}
    data["M"] = torch.cat([xn, obs, torch.zeros_like(fine)], -1)
    data["F"] = torch.cat([xn, obs, fine], -1)
    size = len(xn)
    for tag in ("order", "delta"):
        data[tag] = torch.empty(size, dtype=torch.long, device=xn.device)
        data[tag + "_soft"] = torch.empty((size, 66), dtype=torch.float16, device=xn.device)
    for j in range(0, size, 8192):
        sl = slice(j, j + 8192)
        h = obs[sl].cpu().numpy().astype("f")
        z = xn[sl].cpu().numpy().astype("f")
        u = fine[sl].cpu().numpy().astype("f")
        z = ((z - book["mu"][24:88]) / book["sd"][24:88]).clip(-5, 5)
        a, b, c = teacher.distributions(np.column_stack([h, z, u]), book)
        for tag, vec in (("order", c - b), ("delta", b - a)):
            soft = (vec - book[tag + "_mu"]) * book[tag + "_factor"]
            ix = assign(soft, book[tag + "_book"])
            data[tag][sl] = torch.as_tensor(ix, device=xn.device)
            data[tag + "_soft"][sl] = torch.as_tensor(soft, device=xn.device)
    return data


def model(lex, book, data, arm, seed, device):
    source, code = METHODS[arm]
    torch.manual_seed(seed)
    net = Model(lex, "raw")
    net.inputs = nn.Linear(152 + 66 + 8, 64)
    d = {k: data[k] for k in ("ids", "ac", "cal", "y")}
    d["x"] = data[source]
    if code.endswith("_soft"):
        net.extra = "z"
        d["z"] = data[code]
    elif code:
        net.extra = "permute"
        net.book.copy_(torch.as_tensor(book[code + "_book"], dtype=torch.float32))
        d["stale"] = data[code]
    return net.to(device), d


def destination(group, m):
    return folder(group, m) / "equal"


def train(group, m, device):
    root = destination(group, m)
    root.mkdir(exist_ok=True)
    if all((root / f"{a}-{s}.pt").is_file() for a in METHODS for s in SEEDS):
        return
    stamps, raw = training_arrays(group, m, device)
    lex = lexicon(group, m)
    book = load_spec(group, m)
    inputs = common(raw, book)
    del raw
    for seed in SEEDS:
        for arm in METHODS:
            dest = root / f"{arm}-{seed}.pt"
            if dest.exists():
                continue
            j = time.perf_counter()
            net, d = model(lex, book, inputs, arm, seed, device)
            fit_model(net, seed, stamps, d, device, loss=loss)
            temp = dest.with_suffix(".partial")
            torch.save(
                dict(
                    seed=seed,
                    arm=arm,
                    month=m,
                    params={k: v.detach().cpu() for k, v in net.state_dict().items()},
                ),
                temp,
            )
            temp.replace(dest)
            print(group, m, seed, arm, round(time.perf_counter() - j, 2), flush=True)
            del net, d


def member(panel, arm, seed):
    device = panel.ix.device
    net, d = model(panel.lex, panel.spec, panel.data, arm, seed, device)
    path = destination(panel.group, panel.month) / f"{arm}-{seed}.pt"
    params = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(params["params"])
    return net.eval(), d


def forecast(group, m, device):
    if (store(group) / m / "equal.npz").is_file():
        return
    panel = Panel(group, m)
    panel.sequence(device, extra)
    panel.data = common(panel.data, panel.spec)
    out = dict(y=panel.truth[:, 0].astype(float) / GATE)
    for arm in METHODS:
        values = when_direct(panel, arm, member)
        out.update({k + "__" + arm: v for k, v in values.items()})
    panel.dump("equal", out)
    print("equal", group, m, panel.n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=["client", "cohort", "early"])
    p.add_argument("action", choices=["train", "test"])
    p.add_argument("--months", nargs="+")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.device == "cuda":
        torch.set_float32_matmul_precision("high")
    if a.action == "train" and a.group == "cohort":
        raise ValueError("Additional recipients use the existing client checkpoints.")
    with threadpool_limits(2):
        for m in a.months or periods(a.group):
            (train if a.action == "train" else forecast)(a.group, m, a.device)
