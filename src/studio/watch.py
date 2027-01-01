"""Single-market follow-up. No training, downloads or changes to the issued forecast."""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
from engine.market import GATE, ROOT, utc

COEFFICIENTS = ROOT / "experiments/recovery/schedule/workstation/client.json"
POINTS = np.arange(1, 13)
MODELS = ("v1_word", "v1_base", "direct_word", "direct_base", "direct_raw")


@lru_cache(maxsize=1)
def _frozen():
    return json.loads(COEFFICIENTS.read_text(encoding="utf8"))


def design(lower, p):
    """Rows by checkpoint by feature. Deterministic checkpoints are masked by callers."""
    lower = np.asarray(lower)[..., None]
    p = np.clip(p, 1 / 768, 767 / 768)
    return np.stack(np.broadcast_arrays(
        np.ones_like(p), np.log(p / (1 - p)), (12 - POINTS) / (12 - lower), lower / 12
    ), axis=-1)


def _plan(lower, raw, name):
    raw = np.where(POINTS <= lower, 1., raw)
    scores = design(lower, raw) @ _frozen()["coefficients"][name]
    q = np.where(POINTS <= lower, 1., 1 / (1 + np.exp(-scores)))
    return dict(raw=raw.tolist(), curve=q.tolist(), minutes=5 * int((q > 0.2 + 1e-10).sum()))


def _paths(reader, res, arm):
    """Recreate all paths, including the first 5-minute buffer, from this issue's RNG."""
    import torch
    from language.generate import Generator, STEPS
    from language.tape import clock

    t = int(res["origin"])
    ids = torch.tensor(res["context"], dtype=torch.long, device=reader.device)
    def cal(offsets):
        return torch.as_tensor(clock(t + 300 * offsets[None]), device=reader.device)

    data = dict(ids=ids, cal=cal(np.arange(1 - ids.shape[1], 1)))
    future = cal(np.arange(1, STEPS + 1))
    paths = []
    for seed, model in zip(reader.seeds, reader.run[arm]):
        generator = Generator(model, reader.lex, seed + t)
        _, v = generator.sample(data, future, int(res["draws"]) // len(reader.seeds))
        paths.append(v[0, :, :, 0].cpu().numpy())
    widths = np.concatenate(paths).astype(float)
    # Check every branch before reusing Reader's exact float32 comparison at t+65.
    endpoint = res[arm + "_ar_samples"][0, :, 0]
    if not np.allclose(np.linalg.norm(widths[:, 1:], axis=1), endpoint, rtol=1e-6):
        raise ValueError("未能重建同一批模拟路径")
    return widths / GATE


def _past(history, gate):
    # 241 closes yield 240 returns ending exactly at issue time.
    r = np.diff(np.log(history[-241:, 4])) * 1e4 / gate
    return (r.reshape(12, 20) ** 2).sum(axis=1)


def _rolling(past, future):
    """Squared RV / gate² at +10, +15, ..., +65. Future holds 13 block variances."""
    x = np.concatenate([np.broadcast_to(past, future.shape[:-1] + (12,)), future], axis=-1)
    return np.lib.stride_tricks.sliding_window_view(x, 12, axis=-1)[..., 2:, :].sum(-1)


def forecast(reader, g, res):
    """Use the output of reader.forecast({asset: g}); an inactive alarm has no plans."""
    t = int(res["origin"])
    if t < utc(_frozen()["applicable_from_utc"]) or t != int(g[-1, 0] + 1) * 15 or len(res["units"]) != 1:
        raise ValueError("退警只用于 2026 年 12 月起单个市场、同一截止时刻的预报")
    past = _past(g, float(res["units"][0]) * GATE)
    ratio = float(np.sqrt(past.sum()))
    lower = int((_rolling(past, np.zeros(13)) > 1).sum())
    plans = {}
    if ratio > 1:
        for arm in ("word", "base"):
            flags = _rolling(past, _paths(reader, res, arm) ** 2) > 1
            flags[:, -1] = res[arm + "_ar_samples"][0, :, 0] > GATE
            last = (flags * POINTS).max(-1)
            raw = (last[:, None] >= POINTS).mean(0)
            if abs(raw[-1] - float(res[arm + "_ar_prob"][0])) > 1e-7:
                raise ValueError("退警的路径终点与工作台预报不一致")
            name = "v1_" + arm
            plans[name] = _plan(lower, raw, name)
        from engine.codec import AT
        for arm in ("word", "base", "raw"):
            name = "direct_" + arm
            plans[name] = _plan(lower, float(res[arm][0, AT]), name)
    return dict(past_ratio=ratio, lower=lower, active=ratio > 1, plans=plans)


def resolve(history, target, gate):
    """The 260 target cells start at t, including the 5-minute buffer. Gate is in bp."""
    if len(target) != 260 or target[0, 0] != history[-1, 0] + 1:
        raise ValueError("退警结算需要紧接历史的 65 分钟数据")
    r = np.diff(np.log(np.r_[history[-1, 4], target[:, 4]])) * 1e4 / gate
    rolling = np.sqrt(_rolling(_past(history, gate), (r.reshape(13, 20) ** 2).sum(1)))
    return dict(rolling=rolling.tolist(), actual_minutes=5 * int(((rolling > 1) * POINTS).max()))
