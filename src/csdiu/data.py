"""Synthetic multivariate seasonal series and the ETTh1 loader. Arrays are (n_windows, n_channels, n_steps)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SHARED_PERIOD = 12
CHANNEL_PERIODS = (7, 9, 16, 20)
LOADINGS = (1.0, 0.8, -0.7, 0.9)
SIGMA = 0.3
AR_COEF = 0.5
N_STEPS = 48


@dataclass
class Components:
    shared: np.ndarray
    specific: np.ndarray
    noise: np.ndarray
    amp: np.ndarray
    phase: np.ndarray

    @property
    def x(self) -> np.ndarray:
        return self.shared + self.specific + self.noise


def ar1_noise(rng: np.random.Generator, shape, dist: str = "gaussian", burn_in: int = 64) -> np.ndarray:
    """AR(1) noise with marginal sd SIGMA; Gaussian or Student-t3 innovations."""
    n, k, t = shape
    total = t + burn_in
    if dist == "gaussian":
        e = rng.standard_normal((n, k, total))
    elif dist == "t":
        nu = 3.0
        e = rng.standard_t(nu, (n, k, total)) / np.sqrt(nu / (nu - 2.0))
    else:
        raise ValueError(dist)
    e *= SIGMA * np.sqrt(1.0 - AR_COEF**2)
    x = np.zeros_like(e)
    for i in range(1, total):
        x[..., i] = AR_COEF * x[..., i - 1] + e[..., i]
    return x[..., burn_in:]


def generate(n: int, seed: int, noise: str = "gaussian", n_steps: int = N_STEPS) -> Components:
    rng = np.random.default_rng(seed)
    k = len(CHANNEL_PERIODS)
    t = np.arange(n_steps)[None, None, :]
    amp = rng.uniform(0.7, 1.3, n)
    phase = rng.uniform(0, 2 * np.pi, n)
    w = np.asarray(LOADINGS)[None, :, None]
    shared = amp[:, None, None] * w * np.sin(2 * np.pi * t / SHARED_PERIOD + phase[:, None, None])
    b = rng.uniform(0.3, 0.6, (n, k, 1))
    psi = rng.uniform(0, 2 * np.pi, (n, k, 1))
    periods = np.asarray(CHANNEL_PERIODS)[None, :, None]
    specific = b * np.sin(2 * np.pi * t / periods + psi)
    eps = ar1_noise(rng, (n, k, n_steps), noise)
    return Components(shared, specific, eps, amp, phase)


# ----------------------------------------------------------------------------- normalisation
@dataclass
class Scaler:
    """Per-channel scaling fitted on the training set only."""
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Scaler":
        return cls(x.mean(axis=(0, 2)), x.std(axis=(0, 2)))

    def transform(self, x):
        return (x - self.mean[None, :, None]) / self.std[None, :, None]

    def inverse(self, x):
        return x * self.std[:, None] + self.mean[:, None]


# ----------------------------------------------------------------------------- ETTh1
ETT_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"


def load_etth1(path: str | Path, n_steps: int = N_STEPS, stride_train: int = 4, stride_test: int = 12):
    """ETTh1 train / val / test windows from the standard 12/4/4-month split."""
    import pandas as pd

    df = pd.read_csv(path)
    values = df.drop(columns=["date"]).to_numpy(dtype=np.float64).T
    b1, b2, b3 = 12 * 30 * 24, 16 * 30 * 24, 20 * 30 * 24
    parts = {"train": values[:, :b1], "val": values[:, b1:b2], "test": values[:, b2:b3]}

    def windows(arr, stride):
        idx = range(0, arr.shape[1] - n_steps + 1, stride)
        return np.stack([arr[:, i:i + n_steps] for i in idx])

    return (windows(parts["train"], stride_train), windows(parts["val"], stride_test),
            windows(parts["test"], stride_test), list(df.columns[1:]))
