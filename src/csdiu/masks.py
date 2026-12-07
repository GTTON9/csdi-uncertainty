"""Observation masks. Convention: 1 = observed (conditioning), 0 = hidden (imputation target)."""
from __future__ import annotations

import numpy as np
import torch


# ----------------------------------------------------------------------------- training masks
def training_mask(shape, generator: torch.Generator | None = None, device="cpu") -> torch.Tensor:
    """Random training masks: a 50/50 mixture of scattered points and contiguous blocks."""
    B, K, L = shape
    g = generator
    rates = 0.1 + 0.5 * torch.rand(B, generator=g)
    use_block = torch.rand(B, generator=g) < 0.5
    cond = (torch.rand(B, K, L, generator=g) >= rates[:, None, None]).float()
    for b in torch.nonzero(use_block).flatten().tolist():
        m = torch.ones(K, L)
        target = rates[b].item() * K * L
        while (1 - m).sum() < target:
            ln = int(torch.randint(4, 17, (1,), generator=g))
            c = int(torch.randint(0, K, (1,), generator=g))
            s = int(torch.randint(0, max(1, L - ln + 1), (1,), generator=g))
            m[c, s:s + ln] = 0
        cond[b] = m
    empty = cond.sum(dim=(1, 2)) == 0
    cond[empty, :, 0] = 1
    return cond.to(device)


# ----------------------------------------------------------------------------- test masks
def background_mask(n, K, T, rate, shape, seed, block_len=6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if shape == "scatter":
        return (rng.random((n, K, T)) >= rate).astype(np.float32)
    if shape == "block":
        m = np.ones((n, K, T), dtype=np.float32)
        for i in range(n):
            while (1 - m[i]).mean() < rate:
                c = rng.integers(K)
                s = rng.integers(0, T - block_len + 1)
                m[i, c, s:s + block_len] = 0
        return m
    raise ValueError(shape)


def segment_mask(background: np.ndarray, t0, length, target, visibility, seed) -> np.ndarray:
    """Hide the anomaly segment in the target channel, then reveal round(v * L) of its points."""
    rng = np.random.default_rng(seed)
    m = background.copy()
    for i in range(m.shape[0]):
        seg = np.arange(t0[i], t0[i] + length[i])
        m[i, target[i], seg] = 0
        n_vis = int(round(visibility * len(seg)))
        if n_vis:
            m[i, target[i], rng.choice(seg, n_vis, replace=False)] = 1
    return m


def complementary_masks(K, T, n_groups=4, width=3) -> np.ndarray:
    """n_groups grating masks that together hide every point exactly once."""
    t = np.arange(T)[None, :]
    c = np.arange(K)[:, None]
    g = (t // width + c) % n_groups
    return np.stack([(g != j).astype(np.float32) for j in range(n_groups)])


def near_mask(t0, length, target, K, T, w=6) -> np.ndarray:
    """Target-channel positions within w steps of the segment, outside it."""
    n = len(t0)
    out = np.zeros((n, K, T), dtype=bool)
    for i in range(n):
        lo, hi = max(0, t0[i] - w), min(T, t0[i] + length[i] + w)
        out[i, target[i], lo:hi] = True
        out[i, target[i], t0[i]:t0[i] + length[i]] = False
    return out
