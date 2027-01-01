"""Single-target controls for a 32-word vocabulary.

fit requires torch on CPU for the learned encoders. Applying a saved spec uses
NumPy only. The caller owns chronology: supply only matured training labels.
"""

from __future__ import annotations
import math
import numpy as np

BINS = 32
WIDTH = 66
GATE = 8.754667034436032  # ratio of the hourly alarm to one local five-minute unit
LEVEL_COLUMN = 3 * 16 + 3  # log(.06 + trailing one-hour RV / sqrt(12)), in local units
BATCH = 1024
SCHEDULE = (0.0035, 0.003, 0.002, 0.001, 0.0005)


def book_rms(book, counts):
    """Occupancy-weighted root mean square per active interface element."""
    power = np.mean(np.square(np.asarray(book, float)), axis=1)
    return float(np.sqrt(np.average(power, weights=counts)))


def hourly_y(a, ix, gate=GATE):
    """Match the hour head in language.stream. Pass indexes with i+13 available."""
    v = a[:, 0].astype(float)
    z = np.cumsum(v * v)
    # A row i ends at t. Row i+1 is the buffer. Include i+2,...,i+13.
    rv = np.sqrt(np.maximum(z[ix + 13] - z[ix + 1], 0.0))
    return rv.astype("f").astype(float) / gate


def _standard(x):
    # Same population moments as the reference encoder, without a full n x 64 copy.
    mu = x.mean(0, dtype=float)
    ss = np.zeros(x.shape[1])
    for start in range(0, len(x), 8192):
        u = x[start : start + 8192] - mu
        ss += np.einsum("ij,ij->j", u, u)
    return mu.astype("f"), np.sqrt(ss / len(x)).clip(0.02).astype("f")


def _train(x, response, seed, binary):
    import torch
    from torch import nn
    from torch.nn import functional as F

    mu, sd = _standard(x)
    # Keep the caller's initialization stream unchanged when fitting several controls.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        model = nn.Sequential(
            nn.Linear(64, 96),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(48, 1),
        ).cpu()
        opt = torch.optim.AdamW(model.parameters(), lr=SCHEDULE[0], weight_decay=0.025)
        target = torch.as_tensor(response, dtype=torch.float32)
        loss_fn = F.binary_cross_entropy_with_logits if binary else F.mse_loss
        for rate in SCHEDULE:
            opt.param_groups[0]["lr"] = rate
            for ix in torch.randperm(len(x), device="cpu").split(BATCH):
                u = (x[ix.numpy()] - mu) / sd
                logits = model(torch.from_numpy(np.clip(u, -5.0, 5.0))).squeeze(-1)
                loss = loss_fn(logits, target[ix])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        weights = {k.replace(".", "_"): w.detach().numpy().copy() for k, w in model.named_parameters()}
    return dict(xmean=mu, xsd=sd, **weights)


def score(spec, x):
    """P(Y>1) for risk, log ratio for ratio, log level in gate units for past and vol."""
    kind = str(spec["kind"])
    if kind == "past":
        v = np.expm1(x[:, LEVEL_COLUMN].astype(float)) + 0.94
        return np.log(np.maximum(v * math.sqrt(12.0), 0.06) / GATE)
    out = np.empty(len(x), dtype="f")
    for j in range(0, len(x), 4096):
        block = x[j : j + 4096].astype("f", copy=False)
        h = ((block - spec["xmean"]) / spec["xsd"]).clip(-5.0, 5.0)
        for layer in (0, 3, 6):
            h = h @ spec[f"{layer}_weight"].T + spec[f"{layer}_bias"]
            if layer != 6:
                h /= 1.0 + np.exp(np.clip(-h, -80.0, 80.0))
        h = h.ravel()
        if kind == "risk":
            h = 1.0 / (1.0 + np.exp(np.clip(-h, -80.0, 80.0)))
        out[j : j + len(h)] = h
    return out


def _lloyd(values):
    """Train-only 1D least-squares quantizer. Sorted prefix sums avoid n x 32 arrays."""
    z = np.sort(np.asarray(values, float))
    cs = np.r_[0.0, np.cumsum(z)]
    c = np.quantile(z, (np.arange(BINS) + 0.5) / BINS)
    prev = None
    for _ in range(512):
        cut = np.searchsorted(z, 0.5 * (c[1:] + c[:-1]), side="right")
        if np.array_equal(prev, cut):
            break
        prev = cut
        ix = np.r_[0, cut, len(z)]
        m = np.diff(ix)
        c = np.divide(np.diff(cs[ix]), m, out=c.copy(), where=m > 0)
    return c


def _vectors(c, counts, rms):
    # The point, its ordered thresholds and its interval identity are all known
    # from a single 5-bit ID. No feature from the current row is appended.
    i = np.arange(BINS)
    bits = (i[:, None] > i[None, :-1]).astype(float)
    center = np.average(c, weights=counts)
    step = np.sqrt(np.average((c - center) ** 2, weights=counts))
    linear = (c - center) / max(step, 1e-8)
    cols = [np.eye(BINS), bits, np.repeat(linear[:, None], 3, axis=1)]
    norm = []
    for u in cols:
        u -= np.average(u, axis=0, weights=counts)
        norm.append(u / max(book_rms(u, counts), 1e-8))
    return (np.column_stack(norm) * float(rms)).astype("f")


def encode(spec, values):
    """Nearest center with saturation at the two outer bins. Midpoint ties go low."""
    return np.searchsorted(spec["cuts"], np.asarray(values, float), side="left").astype("u1")


def fit(x, y, seed=302, kind="risk", rms=None):
    """Raw 64-d features, Y=buffered one-hour RV / published gate. Return npz-ready spec.

    risk minimizes binary log loss. vol minimizes log-level squared loss with
    the same lower floor as the sequence model. ratio targets the corresponding
    relative amplitude learned by W. past bins the known trailing
    hourly volatility, with no label use. rms optionally matches this fold's W.
    """
    if kind not in ("risk", "vol", "past", "ratio"):
        raise ValueError("kind must be risk, vol, past or ratio")
    x = np.asarray(x, dtype="f")
    if x.ndim != 2 or x.shape[1] != 64:
        raise ValueError("supply raw 64-column features before standardization")
    spec = dict(kind=kind, seed=int(seed))
    if kind != "past":
        y = np.asarray(y, float).reshape(-1)
        if len(y) != len(x):
            raise ValueError("X and Y must have the same training rows")
        response = y > 1.0 if kind == "risk" else np.log(y.clip(0.06 / GATE))
        if kind == "ratio":
            past = np.exp(x[:, LEVEL_COLUMN].astype(float)) + 0.04
            response = np.log((y * (GATE / math.sqrt(12.0)) + 0.10) / past)
        spec.update(_train(x, response, seed, kind == "risk"))
    pred = score(spec, x)
    c = _lloyd(pred)
    spec.update(centers=c, cuts=0.5 * (c[1:] + c[:-1]))
    counts = np.bincount(encode(spec, pred), minlength=BINS)
    spec.update(counts=counts, book=_vectors(c, counts, 1.0 if rms is None else rms))
    return spec


def infer(spec, x):
    """Return (ids[n], book[32,66]); book[ids] gives the extra feature if needed."""
    return encode(spec, score(spec, x)), spec["book"]
