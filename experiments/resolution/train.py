"""Change the source of 19 historical bits, retaining the original four next-token labels.

Three annual calendars share 16 training markets.  The second contemporary test
cohort reuses the first cohort's fits.  See 方案.md for the comparisons.
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None

import numpy as np
from engine.market import CACHE, BASE, save
from engine.codec import assign
from exp.window import calendar, date
from language.lexicon import Lexicon, network, project, standard, centroids
from language.tape import anchor, elementary, labels, prepare
from study.calendar_training import SEEDS, folder
from cohort.panel import periods, store
from prior.obtain import EVAL

GROUPS = ("cohort", "early", "transfer", "prior")
ARMS = ("minute19", "minute_word", "minute_shape")


def book(m, path):
    """Fit an otherwise identical teacher using only information preserved in one-minute bars."""
    if path.is_file():
        with np.load(path) as f:
            return dict(f)
    X, targets = [], []
    for name in BASE:
        b, t, u = calendar(name, m, train=True)
        _, k, a, _ = prepare(b, t, u)
        ix = np.flatnonzero((t >= date(m, -3)) & (t + 3900 <= date(m, -2)))
        y, keys, w = labels(a, ix)
        X.append(k[ix])
        targets.append(y)
    k = np.vstack(X)
    mu, sd = standard(k)
    k = ((k - mu) / sd).clip(-5, 5)
    teacher = network(k, np.vstack(targets), w, device="cpu")
    p = project(k, teacher)
    center, std = standard(p)
    factor = (np.sqrt(w / w.mean()) / std.clip(0.045)).astype("f")
    z = (p - center) * factor
    c = centroids(z)
    order = np.argsort(c[:, keys.index("amplitude12>1.3")])
    both = dict(
        **teacher,
        mu=mu,
        sd=sd,
        center=center,
        factor=factor,
        word=c[order],
        shape=np.pad(centroids(k), ((0, 0), (0, 2))),
        n=np.array(len(k)),
    )
    save(path, **both)
    return both


def encode(b, u, k, lex, spec):
    """Current history only. b[:, :11] contains the fields recoverable from minute bars."""
    x = ((k - spec["mu"]) / spec["sd"]).clip(-5, 5)
    z = ((project(x, spec) - spec["center"]) * spec["factor"]).astype("f")
    word = assign(z, spec["word"])
    shape = assign(x, spec["shape"][:, :64])
    # A concentration bit derived exclusively from the length and the
    # Euclidean norm of the five minute returns.
    v = b[:, 3] / u[0]
    concentrated = (b[:, 2] ** 2 <= 2 * b[:, 3] ** 2) & (v > 0)
    past = elementary(v, b[:, 0] / u[0], b[:, 4] / u[2], v * concentrated)
    return dict(
        wk=word.astype("u1"), sk=shape.astype("u1"), past=past, kc=anchor(lex.amp[past[:, 0]])[:, None]
    )


def prepare_train(m):
    tic = time.monotonic()
    path = folder(m) / "minute"
    output = path / "train.npz"
    if output.exists():
        return
    lex = Lexicon(folder(m) / "lexicon.npz")
    spec = book(m, path / "book.npz")
    times = np.load(folder(m) / "inputs" / "time.npy")
    rows = {}
    for name, stamps in zip(BASE, times):
        b, t, u = calendar(name, m, train=True)
        ix = np.searchsorted(t, stamps)
        assert np.array_equal(t[ix], stamps)
        _, k, _, _ = prepare(b, t, u)
        obs = encode(b, u, k, lex, spec)
        for key, val in obs.items():
            rows.setdefault(key, []).append(val[ix])
    save(output, **{key: np.concatenate(v) for key, v in rows.items()})
    print("prepared", m, int(spec["n"]), round(time.monotonic() - tic, 1), flush=True)


def data_for(arm, data):
    # Targets use the original ids including the W label. Only past_ids is changed.
    compact = arm == "minute19"
    return dict(
        ids=data["ids"],
        cal=data["cal"],
        stale=data["sk" if arm == "minute_shape" else "wk"],
        ac=data["kc"] if compact else data["ac"],
        **({"past": data["past"]} if compact else {}),
    )


def make(arm, lex, spec, seed, device):
    import torch
    from language.model import Model

    class Reader(Model):
        def encoder(self, data, cache=None):
            if "past" in data:
                data = dict(data, ids=data["past"])
            return super().encoder(data, cache)

    torch.manual_seed(seed)
    reader = Reader(lex, "word")
    reader.extra = "permute"  # separate path for frozen same-size code; no time lag here
    reader.book.copy_(
        torch.as_tensor(spec["shape" if arm == "minute_shape" else "word"], dtype=torch.float32)
    )
    return reader.to(device)


def train(m, device):
    import torch
    from study.comparison_train import fit_model
    from study.calendar_training import tensors

    path = folder(m) / "minute"
    if all((path / f"{k}-{s}.pt").exists() for k in ARMS for s in SEEDS):
        return
    lex = Lexicon(folder(m) / "lexicon.npz")
    with np.load(path / "book.npz") as z:
        spec = dict(z)
    times, obs = tensors(m, device)
    with np.load(path / "train.npz") as z:
        for name, arr in z.items():
            obs[name] = torch.as_tensor(
                arr, dtype=torch.long if arr.dtype.kind == "u" else None, device=device
            )
    for seed in SEEDS:
        for arm in ARMS:
            f = path / f"{arm}-{seed}.pt"
            if f.is_file():
                continue
            data = dict(data_for(arm, obs), y=obs["y"])
            tic = time.monotonic()
            model = make(arm, lex, spec, seed, device)
            fit_model(model, seed, times, data, device)
            tmp = f.with_suffix(".part")
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, tmp)
            tmp.replace(f)
            print("trained", m, seed, arm, round(time.monotonic() - tic, 2), flush=True)


def forecast(group, m, device):
    import torch
    import cohort.observations as roster
    from cohort.forecast import when_direct
    from prior.obtain import names as prior_names
    from transfer.forecast import roster_for
    from engine.market import GATE

    if (store(group) / m / "minute.npz").exists():
        return
    roster.test_names = lambda g: prior_names() if g == "prior" else roster_for(g)
    panel = roster.Panel(group, m)
    path = panel.home / "walk" / m / "sequence" / "minute"
    with np.load(path / "book.npz") as z:
        spec = dict(z)

    def extra(panel, s, raw, sub, x, k, a, c, sel):
        b, _, u = raw
        values = encode(b[sub], u, k, panel.lex, spec)
        return {name: v[sel] for name, v in values.items()}

    def member(p, arm, seed):
        net = make(arm, p.lex, spec, seed, device)
        net.load_state_dict(
            torch.load(path / f"{arm}-{seed}.pt", map_location=device, weights_only=True)
        )
        return net.eval(), data_for(arm, p.data)

    panel.sequence(device, extra, light=True)
    out = dict(y=panel.truth[:, 0].astype(float) / GATE)
    for arm in ARMS:
        scores = when_direct(panel, arm, member)
        for key in ("p", "ipd", "seeds"):
            out[key + "__" + arm] = scores[key]
    panel.dump("minute", out)
    print("scored", group, m, panel.n, flush=True)


def run(a):
    for group in a.groups:
        if group == "transfer" and a.task != "score":
            continue
        months = a.months or (EVAL if group == "prior" else periods(group))
        env = os.environ.copy()
        if group == "prior" or (group == "early" and a.task != "score"):
            env["QL_DATA"] = str(CACHE / group / "run")
        print(a.task, group, months, flush=True)
        # One calendar per process; successful monthly files are reused on restart.
        for attempt in range(a.attempts):
            r = subprocess.run(
                [
                    sys.executable,
                    "-Bu",
                    __file__,
                    a.task,
                    "--inner",
                    "--groups",
                    group,
                    "--months",
                    *months,
                    "--device",
                    a.device,
                ],
                cwd=ROOT,
                env=env,
            )
            if r.returncode == 0:
                break
            if attempt + 1 == a.attempts:
                r.check_returncode()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("prepare", "fit", "score"))
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    p.add_argument("--months", nargs="+")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--attempts", type=int, default=1)
    p.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.inner:
        import torch
        from threadpoolctl import threadpool_limits

        torch.set_num_threads(2)
        if a.device == "cuda" and a.task == "fit":
            torch.set_float32_matmul_precision("high")
        with threadpool_limits(2):
            for m in a.months:
                if a.task == "prepare":
                    prepare_train(m)
                elif a.task == "fit":
                    train(m, a.device)
                else:
                    forecast(a.groups[0], m, a.device)
    else:
        run(a)
