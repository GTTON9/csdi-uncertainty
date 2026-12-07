"""Figure 1: sample bands on single test windows, anomalous run vs clean twin.

python analysis/examples.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))
from csdiu import anomalies as an
from csdiu import masks, paired
from style import COL, savefig, setup

sys.path.insert(0, str(ROOT / "experiments"))
from run import load


def main(models=(("base_s0", "CSDI"), ("contam_s0", "positive control")), m=4.0, v=0.5, window=3):
    setup()
    ts = paired.synthetic_testset(8, seed=777)
    n, K, T = ts.shape
    pl = ts.placement
    bg = masks.background_mask(n, K, T, 0.3, "scatter", 1)
    kinds = list(an.TYPES)
    fig, axes = plt.subplots(len(models), len(kinds), figsize=(10, 3.6), sharex=True, sharey="col")
    t = np.arange(T)
    i = window
    c = pl.target[i]
    for r, (model, label) in enumerate(models):
        _, ev = load(model, 64, None, False)
        for j, kind in enumerate(kinds):
            delta, _ = ts.anomaly(kind, m, "single", seed=5)
            x_a = ts.x + delta
            cond = masks.segment_mask(bg, pl.t0, ts.seglen(kind), pl.target, v, 2)
            sa = ev.sample(x_a, cond, 11)
            sc = ev.sample(ts.x, cond, 12)
            ax = axes[r, j]
            s0, L = pl.t0[i], ts.seglen(kind)[i]
            ax.axvspan(s0 - 0.5, s0 + L - 0.5, color="0.9", zorder=0)
            for smp, col, lab in ((sc, COL["clean"], "clean twin"), (sa, COL["anom"], "anomalous run")):
                lo, hi = np.quantile(smp[i, :, c], [0.05, 0.95], axis=0)
                ax.fill_between(t, lo, hi, color=col, alpha=0.3, lw=0, label=f"90% band, {lab}")
            ax.plot(t, x_a[i, c], color="k", lw=0.7, ls="--", label="true anomalous series")
            obs = cond[i, c] > 0
            ax.scatter(t[obs], x_a[i, c, obs], s=4, color="k", zorder=3, label="observed")
            ax.set_xlim(s0 - 10, s0 + L + 10)
            if r == 0:
                ax.set_title(kind)
            if j == 0:
                ax.set_ylabel(label)
            if r == len(models) - 1:
                ax.set_xlabel("time")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06), fontsize=7.5)
    fig.tight_layout()
    savefig(fig, "fig1_examples")


if __name__ == "__main__":
    main()
