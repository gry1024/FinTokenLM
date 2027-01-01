"""Cross intensity/decoder scale and displacement, holding the learned minute code fixed."""

from pathlib import Path
import argparse
import sys
import time
import os
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None

from resolution.train import GROUPS, SEEDS, EVAL, periods, store, folder, encode, make, Lexicon, CACHE

ARMS = ("fine_I", "fine_D")
TAG = "crossed"


def inputs(arm, data):
    # ids still holds the ORIGINAL four next targets for all four cells.
    fine = data["ids"][:, :3]
    minute = data["past"]
    past = minute.clone()
    j = 0 if arm == "fine_I" else 2
    past[:, j] = fine[:, j]
    return dict(
        ids=data["ids"],
        past=past,
        cal=data["cal"],
        stale=data["wk"],
        ac=data["ac"] if j == 0 else data["kc"],
    )


def train(m, device):
    import torch
    from study.calendar_training import tensors
    from study.comparison_train import fit_model

    path = folder(m) / "minute"
    if all((path / f"{k}-{s}.pt").exists() for k in ARMS for s in SEEDS):
        return
    lex = Lexicon(folder(m) / "lexicon.npz")
    with np.load(path / "book.npz") as z:
        spec = dict(z)
    times, data = tensors(m, device)
    with np.load(path / "train.npz") as z:
        for key in ("wk", "kc", "past"):
            data[key] = torch.as_tensor(z[key], dtype=None if key == "kc" else torch.long, device=device)
    assert torch.equal(data["ids"][:, 1], data["past"][:, 1])
    for seed in SEEDS:
        for arm in ARMS:
            out = path / f"{arm}-{seed}.pt"
            if out.exists():
                continue
            t = time.monotonic()
            read = make(arm, lex, spec, seed, device)
            fit_model(read, seed, times, dict(inputs(arm, data), y=data["y"]), device)
            tmp = out.with_suffix(".part")
            torch.save({k: v.detach().cpu() for k, v in read.state_dict().items()}, tmp)
            tmp.replace(out)
            print("trained", m, seed, arm, round(time.monotonic() - t, 2), flush=True)


def forecast(group, m, device):
    import torch
    import cohort.observations as roster
    from cohort.forecast import when_direct
    from prior.obtain import names as prior_names
    from transfer.forecast import roster_for
    from engine.market import GATE

    if (store(group) / m / (TAG + ".npz")).exists():
        return
    roster.test_names = lambda g: prior_names() if g == "prior" else roster_for(g)
    panel = roster.Panel(group, m)
    path = panel.home / "walk" / m / "sequence" / "minute"
    with np.load(path / "book.npz") as z:
        spec = dict(z)

    def features(panel, s, raw, sub, x, k, a, c, sel):
        b, _, u = raw
        record = encode(b[sub], u, k, panel.lex, spec)
        return {key: record[key][sel] for key in ("wk", "kc", "past")}

    def member(p, arm, seed):
        model = make(arm, p.lex, spec, seed, device)
        model.load_state_dict(
            torch.load(path / f"{arm}-{seed}.pt", map_location=device, weights_only=True)
        )
        return model.eval(), inputs(arm, p.data)

    panel.sequence(device, features, light=True)
    assert torch.equal(panel.data["ids"][:, 1], panel.data["past"][:, 1])
    out = dict(y=panel.truth[:, 0].astype(float) / GATE)
    for arm in ARMS:
        out["p__" + arm] = when_direct(panel, arm, member)["p"]
    panel.dump(TAG, out)
    print("scored", group, m, panel.n, flush=True)


def run(a):
    for group in a.groups:
        if group == "transfer" and a.task == "fit":
            continue
        months = a.months or (EVAL if group == "prior" else periods(group))
        env = os.environ.copy()
        if group == "prior" or (group == "early" and a.task == "fit"):
            env["QL_DATA"] = str(CACHE / group / "run")
        for attempt in range(a.attempts):
            proc = subprocess.run(
                [
                    sys.executable,
                    "-Bu",
                    __file__,
                    a.task,
                    "--inner",
                    "--device",
                    a.device,
                    "--groups",
                    group,
                    "--months",
                    *months,
                ],
                env=env,
                cwd=ROOT,
            )
            if proc.returncode == 0:
                break
            if attempt + 1 == a.attempts:
                proc.check_returncode()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("fit", "score"))
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    p.add_argument("--months", nargs="+")
    p.add_argument("--attempts", type=int, default=1)
    p.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    a = p.parse_args()
    if a.inner:
        import torch
        from threadpoolctl import threadpool_limits

        torch.set_num_threads(2)
        if a.device == "cuda" and a.task == "fit":
            torch.set_float32_matmul_precision("high")
        with threadpool_limits(2):
            for month in a.months:
                if a.task == "fit":
                    train(month, a.device)
                else:
                    forecast(a.groups[0], month, a.device)
    else:
        run(a)
