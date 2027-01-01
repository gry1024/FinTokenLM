"""Time only the incremental second opinion on the first 24 actual batches."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import process_time_ns

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
for _sub in ("src", "data", "experiments"): sys.path.insert(0, str(Path(HERE.parents[2]) / _sub)) if (Path(HERE.parents[2]) / _sub).is_dir() else None
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


@torch.inference_mode()
def benchmark(group):
    if group == "prior":
        os.environ.setdefault("QL_DATA", str(Path.home() / ".cache/quantllm/field/prior/run"))
    from prior.classic.fit import train
    from prior.classic.read import panel as saved
    from classic.reader import logit
    from engine.market import GATE
    from engine.codec import assign, predicted_cdf
    from cohort import panel
    from language.model import Model, mix
    from language.lexicon import project
    from language.tape import raw_features, anchor, clock, elementary
    from study.calendar_training import SEEDS

    meta, obs, p = saved(group)
    m = meta["months"][0]
    lex = panel.lexicon(group, m)
    d = lex.d
    fitted, _ = train(group, m, lex, panel.specs(group, m))
    beta, residual = fitted["har"]
    nets = []
    for s in SEEDS:
        model = Model(lex, "word")
        path = panel.home(group) / "walk" / m / "sequence" / f"word-{s}.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["params"])
        nets.append(model.eval())

    dates = np.unique(obs["t"])[:24]
    names = [meta["assets"][a] for a in obs["asset"][obs["t"] == dates[0]]]
    histories = []
    for symbol in names:
        (b, t, u), ix, reference = panel.retrieve(group, symbol, m)
        assert np.array_equal(reference[:24], dates)
        x = raw_features(b[:ix[23] + 1], u)[0]
        # X already prepared the standardised continuous history before this second call.
        x = ((x - d["xmean"]) / d["xsd"]).clip(-5, 5)
        histories.append((b, u, x, ix))

    def codes(x):
        flat = x.reshape(-1, 64)
        states = ((project(flat, d) - d["center"]) * d["factor"]).astype("f")
        return assign(states, d["book"]).reshape(x.shape[:-1])

    def model_t(b, u, x, cal):
        values = b[:, :, 11] / u[:, 0, None]
        body = b[:, :, 0] / u[:, 0, None]
        qty = b[:, :, 4] / u[:, 2, None]
        peak = b[:, :, 12] / u[:, 0, None]
        ipd = elementary(values.ravel(), body.ravel(), qty.ravel(), peak.ravel()).reshape(*values.shape, 3)
        ids = np.concatenate([ipd, codes(x)[..., None]], axis=2)
        data = dict(ids=torch.as_tensor(ids, dtype=torch.long), cal=torch.as_tensor(cal))
        scale = torch.tensor([anchor(lex.amp[v[:, 0]])[-1] for v in ipd])
        params = []
        for net in nets:
            h, _ = net.encoder(data)
            params.append(mix(net.hour(h[:, -1]), scale, True).numpy())
        return predicted_cdf(np.stack(params), grid=np.array([1.]))[:, 0]

    def second(k, b, u, x, cal):
        if k == "T":
            return model_t(b, u, x, cal)
        v = (b[:, :, 11] / u[:, 0, None]).astype("f").astype(float)
        z = np.column_stack([np.log(.1 + np.sqrt(12 * (v[:, -s:]**2).mean(1)))
                             for s in (12, 72, 288)]).astype("f")
        if k == "HAR":
            gap = np.log(GATE + .1) - np.column_stack([np.ones(len(z)), z]) @ beta
            return 1 - np.searchsorted(residual, gap, side="right") / len(residual)
        if k == "LRW":
            return logit(fitted["last"], z, codes(x[:, -1]))
        return logit(fitted["logit"], z)

    errors = dict(T=0., HAR=0., LR=0., LRW=0.)
    timing = {k: [] for k in errors}
    rng = np.random.default_rng(3132)
    for index, t in enumerate(dates):
        batch = []
        for b, u, x, ix in histories:
            sl = slice(ix[index] - 287, ix[index] + 1)
            batch.append((b[sl], u, x[sl]))
        args = [np.stack(v) for v in zip(*batch)]
        cal = clock(np.full((len(names), 1), int(t)) + 300 * np.arange(-287, 1))
        pos = obs["t"] == t
        raw = p["X"][pos]
        for k in rng.permutation(list(timing)):
            q = second(k, *args, cal)
            errors[k] = max(errors[k], float(np.max(abs(p[k][pos] - q))))
            repeats = 2 if k == "T" else 50
            start = process_time_ns()
            for _ in range(repeats):
                q = second(k, *args, cal)
                _ = .75 * raw + .25 * q
            timing[k].append((process_time_ns() - start) / repeats / 1e6)
    print(group, len(names), "markets, max error", errors)
    assert max(errors.values()) < 1.e-5
    machine = next(x.split(":")[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                   if x.startswith("model name"))
    return dict(group=group, first_day=m + "-01", markets=names, hours=len(dates), nominal_threads=1,
                max_error=errors, machine=machine, torch=str(torch.__version__), numpy=np.__version__,
                milliseconds=timing, median={k:float(np.median(v)) for k, v in timing.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("transfer", "prior"))
    a = parser.parse_args()
    result = benchmark(a.group)
    print(result["median"])
    (HERE / f"cpu-{a.group}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf8")
