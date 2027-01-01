"""Run the fixed July sequence models without any monthly updates."""

from pathlib import Path
import sys, time, subprocess, argparse
import numpy as np
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(ROOT) / _sub)) if (Path(ROOT) / _sub).is_dir() else None
from alphabet import run
from cohort import observations, panel
from cohort.forecast import when_direct
from engine.market import save, CACHE, GATE
from meaning.transfer import obtain

JULY = "2026-07"
OUT = CACHE / "alphabet-keep"


def source(m, a):
    r = panel.retrieve("keep-july", a, m)
    if r is None:
        return
    (b, t, _), j, h = r
    units = panel.scale(panel.monthfile("keep-july", a, "2026-04")[0])
    return (b, t, units), j, h


def forecast(m, device):
    dest = OUT / (m + ".npz")
    if dest.exists():
        return
    start = time.monotonic()
    names = obtain.load()["assets"]
    # Prediction clock follows August-November. Model loading stays on July.
    registry, clock = observations.test_names, observations.calendar
    try:
        observations.test_names = lambda group: names
        observations.calendar = lambda group, _: clock(group, m)
        p = observations.Panel("cohort", JULY, source=lambda a: source(m, a))
    finally:
        observations.test_names, observations.calendar = registry, clock
    models = run.load_fit(JULY)
    student = run.read_student(JULY)

    def more(p, sym, raw, sub, x, k, a, c, sel):
        positions = np.arange(len(raw[1]))[sub][sel]
        return run.make_codes(raw, positions, p.lex, p.specs, models, student)

    p.sequence(device, more)

    def member(p, arm, seed):
        net = run.model(p.lex, arm, seed, device)
        net.load_state_dict(
            torch.load(run.DIR / JULY / f"{arm}-{seed}.pt", weights_only=True, map_location=device)
        )
        return net.eval(), run.select(p.data, arm)

    prev = []
    for _, (b, t, u), ix, h in p.observations:
        prev.append(np.linalg.norm(b[ix[:, None] + np.arange(-11, 1), 11], axis=1) / u[0] / GATE)
    data = dict(
        t=p.when,
        asset=p.c.astype("u1"),
        previous=np.concatenate(prev),
        truth=p.truth[:, 0].astype(float) / GATE,
    )
    for key in ("C", "V", "D", "E", "R"):
        data[key] = p.data[key][p.ix].cpu().numpy().astype("u1")
    for arm in (*run.ARMS, *run.OLD):
        v = when_direct(p, arm, member) if arm in run.ARMS else when_direct(p, run.OLD[arm])
        for key in ("p", "seeds", "ipd"):
            data[key + "__" + arm] = v[key].astype("f")
        print(m, arm, len(p.when), round(time.monotonic() - start, 2), flush=True)
    order = np.lexsort((p.c, p.when))
    save(dest, **{k: v[order] for k, v in data.items()})


def execute():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--attempts", type=int, default=1)
    args = p.parse_args()
    if args.attempts > 1:
        for i in range(args.attempts):
            r = subprocess.run([sys.executable, "-Bu", __file__, "--device", args.device])
            if r.returncode == 0:
                return
        r.check_returncode()
    torch.set_num_threads(2)
    with threadpool_limits(2):
        for m in obtain.MONTHS[4:]:
            forecast(m, args.device)


if __name__ == "__main__":
    execute()
