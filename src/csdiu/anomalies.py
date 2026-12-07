"""Injection of five anomaly types, with magnitude matched by RMS across types."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TYPES = ("spike", "level", "frequency", "variance", "amplitude")
SPIKE_SHAPE = np.array([1.0, 0.5, 0.25, 0.125])


@dataclass
class Placement:
    t0: np.ndarray
    length: np.ndarray
    target: np.ndarray
    sign: np.ndarray


def segment_length(kind: str, L: int) -> int:
    return len(SPIKE_SHAPE) if kind == "spike" else L


def make_placement(n: int, n_channels: int, n_steps: int, L: int, seed: int, margin: int = 6,
                   targets=None) -> Placement:
    """Random segment start, target channel and sign."""
    rng = np.random.default_rng(seed)
    t0 = rng.integers(margin, n_steps - L - margin + 1, n)
    target = rng.integers(0, n_channels, n) if targets is None else np.asarray(targets)
    sign = rng.choice([-1.0, 1.0], n)
    return Placement(t0, np.full(n, L), target, sign)


def _moving_average(v: np.ndarray, w: int = 24) -> np.ndarray:
    pad = np.pad(v, (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(pad, np.ones(w) / w, mode="valid")


def _shape(kind, i, c, seg, ctx):
    L = len(seg)
    sign = ctx["sign"][i]
    if kind == "spike":
        return sign * SPIKE_SHAPE[:L]
    if kind == "level":
        return sign * np.ones(L)
    if kind == "variance":
        return ctx["rng"].standard_normal(L)
    x = ctx["x"]
    if ctx.get("shared") is None:
        if kind == "amplitude":
            v = x[i, c]
            return (v - _moving_average(v))[seg]
        if kind == "frequency":
            T = x.shape[-1]
            src = np.clip(seg[0] + 2 * (seg - seg[0]), 0, T - 1)
            return x[i, c, src] - x[i, c, seg]
    else:
        shared = ctx["shared"]
        if kind == "amplitude":
            return shared[i, c, seg].copy()
        if kind == "frequency":
            a = ctx["shared_amp"][i, c]
            theta0 = ctx["shared_phase"][i] + 2 * np.pi * seg[0] / ctx["shared_period"]
            new = a * np.sin(theta0 + 2 * 2 * np.pi * (seg - seg[0]) / ctx["shared_period"])
            return new - shared[i, c, seg]
    raise ValueError(kind)


def inject(kind: str, m: float, placement: Placement, x: np.ndarray, noise_sd,
           scope: str = "single", seed: int = 0, shared=None, shared_amp=None,
           shared_phase=None, shared_period: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Return the additive perturbation delta and the label mask, both (n, K, T)."""
    rng = np.random.default_rng(seed)
    n, K, T = x.shape
    noise_sd = np.broadcast_to(np.asarray(noise_sd, dtype=float), (K,))
    ctx = dict(x=x, sign=placement.sign, rng=rng, shared=shared, shared_amp=shared_amp,
               shared_phase=shared_phase, shared_period=shared_period)
    delta = np.zeros_like(x)
    label = np.zeros(x.shape, dtype=bool)
    for i in range(n):
        L = segment_length(kind, int(placement.length[i]))
        seg = np.arange(placement.t0[i], placement.t0[i] + L)
        tc = int(placement.target[i])
        chans = [tc] if scope == "single" else list(range(K))
        base = _shape(kind, i, tc, seg, ctx)
        scale = m * noise_sd[tc] / (np.sqrt(np.mean(base**2)) + 1e-12)
        for c in chans:
            if c == tc:
                d = base
            else:
                d = _shape(kind, i, c, seg, ctx)
                if kind in ("spike", "level", "variance"):
                    d = d * noise_sd[c] / noise_sd[tc]
            delta[i, c, seg] = scale * d
            label[i, c, seg] = True
    return delta, label


def contaminate(comp, frac: float, seed: int, mags=(1, 2, 3, 4), L: int = 12, kinds=TYPES):
    """Positive-control training data: add one anomaly to a share frac of the windows."""
    from .data import LOADINGS, SHARED_PERIOD, SIGMA

    rng = np.random.default_rng(seed)
    x = comp.x.copy()
    n, K, T = x.shape
    pl = make_placement(n, K, T, L, seed + 1)
    hit = rng.random(n) < frac
    kind = rng.choice(list(kinds), n)
    mag = rng.choice(np.asarray(mags, dtype=float), n)
    amp = comp.amp[:, None] * np.asarray(LOADINGS)[None, :]
    for k in kinds:
        for m in np.unique(mag):
            idx = np.nonzero(hit & (kind == k) & (mag == m))[0]
            if not len(idx):
                continue
            sub = Placement(pl.t0[idx], pl.length[idx], pl.target[idx], pl.sign[idx])
            d, _ = inject(k, float(m), sub, x[idx], SIGMA, "single", seed + len(idx),
                          comp.shared[idx], amp[idx], comp.phase[idx], SHARED_PERIOD)
            x[idx] += d
    return x
