"""How often C2's heavy-tailed training noise produces anomaly-like events.

python analysis/tail_events.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from csdiu.data import SIGMA, ar1_noise


def segments(dist, n=5000, seed=1):
    u = ar1_noise(np.random.default_rng(seed), (n, 4, 48), dist) / SIGMA
    return np.lib.stride_tricks.sliding_window_view(u, 12, axis=-1).reshape(-1, 12)


def sustained(w):
    return np.maximum((w > 1).sum(-1), (w < -1).sum(-1)) >= 8


if __name__ == "__main__":
    for dist in ("gaussian", "t"):
        w = segments(dist)
        rms = np.sqrt((w ** 2).mean(-1))
        big = w[rms >= 4]
        line = f"{dist:8s} segments with RMS>=4 sigma: {(rms >= 4).mean() * 100:.3f}%   sustained: {sustained(w).mean() * 100:.3f}%"
        if len(big):
            e = big ** 2
            top4 = np.max(np.lib.stride_tricks.sliding_window_view(e, 4, axis=-1).sum(-1), axis=-1) / e.sum(-1)
            line += f"   energy share in 4 consecutive points (median): {np.median(top4):.2f}"
        print(line)
