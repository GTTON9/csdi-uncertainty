"""All quantitative report figures, from results/tables/*.csv (run analysis/summarize.py first).

python analysis/figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from style import COL, KIND_COL, SCORE_COL, SCORE_LAB, savefig, setup

TAB = ROOT / "results" / "tables"
KINDS = ["spike", "level", "frequency", "variance", "amplitude"]
MC_BAND = None


def tab(name):
    f = TAB / f"{name}.csv"
    return pd.read_csv(f) if f.exists() else None


def errbar(ax, x, df, col, lo, hi, **kw):
    ax.errorbar(x, df[col], yerr=[df[col] - df[lo], df[hi] - df[col]], capsize=2, **kw)


def null_band(g, model="base_s0"):
    """Monte-Carlo null range of R at v = 0 (fully hidden anomaly)."""
    z = g[(g.tag == "e1") & (g.v == 0) & (g.model == model)]
    return z.R_lo.min(), z.R_hi.max()


# ----------------------------------------------------------------------------- Fig 2
NOMINAL90 = {16: 0.807, 32: 0.849, 64: 0.874}


def fig_visibility(g):
    """R and anomalous coverage vs visible share v."""
    e1 = g[(g.tag == "e1") & (g.model == "base_s0")]
    lo, hi = null_band(g)
    mags = sorted(e1.m.unique())
    fig, axes = plt.subplots(2, len(mags), figsize=(6.8, 4.0), sharey="row", sharex=True)
    for j, m in enumerate(mags):
        ax = axes[0, j]
        ax.axhspan(lo, hi, color=COL["null"], alpha=0.5, lw=0, label="null band ($v=0$)")
        ax.axhline(1, color="k", lw=0.6)
        for k in KINDS:
            d = e1[(e1.kind == k) & (e1.m == m)].sort_values("v")
            off = (KINDS.index(k) - 2) * 0.012
            errbar(ax, d.v + off, d, "R", "R_lo", "R_hi", color=KIND_COL[k], marker="o", ms=4, lw=1.3,
                   label=k)
        ax.set_ylim(0.82, 1.1)
        ax.set_title(f"magnitude $m = {m:g}\\sigma$")
        ax = axes[1, j]
        for k in KINDS:
            d = e1[(e1.kind == k) & (e1.m == m)].sort_values("v")
            off = (KINDS.index(k) - 2) * 0.012
            errbar(ax, d.v + off, d, "cov90_anom", "cov90_anom_lo", "cov90_anom_hi", color=KIND_COL[k],
                   marker="o", ms=4, lw=1.3)
        d = e1[e1.m == m].groupby("v").cov90_clean.mean()
        ax.plot(d.index, d.values, color="k", ls=":", lw=1.4, label="clean twin")
        ax.axhline(NOMINAL90[32], color="k", lw=0.8, label="nominal ($S=32$)")
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75], ["0", ".25", ".5", ".75"])
    axes[0, 0].set_ylabel("spread ratio $R$")
    axes[1, 0].set_ylabel("coverage of\nanomalous values")
    fig.supxlabel("visible share of the anomalous segment, $v$", fontsize=10, y=0.02)
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", ncol=4, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.10), columnspacing=1.2, handlelength=1.8)
    fig.tight_layout()
    savefig(fig, "fig2_visibility")


# ----------------------------------------------------------------------------- Fig 1 (comparison)
TRAIN_SETS = (("base_s0", "clean, light-tailed"), ("tnoise_s0", "C2: heavy-tailed noise"),
              ("contam_s0", "C1: unlabeled anomalies"), ("etth1_s0", "ETTh1 (real data)"))


def fig_visibility_all(g, m=4.0):
    """Main grid: R and coverage vs visible share v for the four training distributions."""
    e1 = g[(g.tag == "e1") & (g.m == m)]
    lo, hi = null_band(g)
    cols = [(mod, lab) for mod, lab in TRAIN_SETS if (e1.model == mod).any()]
    fig, axes = plt.subplots(2, len(cols), figsize=(6.8, 3.9), sharey="row", sharex=True)
    for j, (mod, lab) in enumerate(cols):
        d_m = e1[e1.model == mod]
        ax = axes[0, j]
        ax.axhspan(lo, hi, color=COL["null"], alpha=0.5, lw=0, label="null band")
        ax.axhline(1, color="k", lw=0.6)
        for k in KINDS:
            d = d_m[d_m.kind == k].sort_values("v")
            off = (KINDS.index(k) - 2) * 0.012
            errbar(ax, d.v + off, d, "R", "R_lo", "R_hi", color=KIND_COL[k], marker="o", ms=3.5, lw=1.2,
                   label=k)
        ax.set_title(lab, fontsize=9)
        ax = axes[1, j]
        for k in KINDS:
            d = d_m[d_m.kind == k].sort_values("v")
            off = (KINDS.index(k) - 2) * 0.012
            errbar(ax, d.v + off, d, "cov90_anom", "cov90_anom_lo", "cov90_anom_hi", color=KIND_COL[k],
                   marker="o", ms=3.5, lw=1.2)
        c = d_m.groupby("v").cov90_clean.mean()
        ax.plot(c.index, c.values, color="k", ls=":", lw=1.4, label="clean twin")
        ax.axhline(NOMINAL90[32], color="k", lw=0.8, label="nominal ($S=32$)")
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75], ["0", ".25", ".5", ".75"])
    axes[0, 0].set_ylabel("spread ratio $R$")
    axes[1, 0].set_ylabel("coverage of\nanomalous values")
    fig.supxlabel(f"visible share of the anomalous segment, $v$  (magnitude $m={m:g}\\sigma$)", fontsize=9.5, y=0.02)
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="upper center", ncol=4, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.10), columnspacing=1.2, handlelength=1.8)
    fig.tight_layout()
    savefig(fig, "fig1_visibility_all")


# ----------------------------------------------------------------------------- Fig 3
def fig_coverage_auc(g):
    """Matched AUROC of three scores."""
    e1 = g[(g.tag == "e1") & (g.model == "base_s0")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.6), sharey=True)
    width = 0.13
    xs = np.arange(len(KINDS))
    for ax, v in zip(axes, (0.0, 0.5)):
        i = 0
        for m in (2, 4):
            for sc in ("abs_err", "sd", "z"):
                d = e1[(e1.v == v) & (e1.m == m)].set_index("kind").reindex(KINDS)
                y = d[f"{sc}_auroc"]
                ax.bar(xs + (i - 2.5) * width, y, width, color=SCORE_COL[sc], alpha=1.0 if m == 4 else 0.45,
                       yerr=[y - d[f"{sc}_auroc_lo"], d[f"{sc}_auroc_hi"] - y], capsize=1, error_kw=dict(lw=0.6),
                       label=f"{SCORE_LAB[sc]}, m = {m}")
                i += 1
        ax.axhline(0.5, color="k", lw=0.6)
        ax.set_ylim(0.2, 1.02)
        ax.set_xticks(xs, KINDS)
        ax.set_title(f"({'a' if v == 0 else 'b'}) visible share v = {v:g}")
    axes[0].set_ylabel("matched AUROC")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=7.5, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    savefig(fig, "fig3_auc")


# ----------------------------------------------------------------------------- Fig 4
CELLS = ["none", "temporal", "cross", "full", "cross_v0"]
CELL_LAB = {"none": "none\n(sanity)", "temporal": "temporal\nonly", "cross": "cross-channel\nonly",
            "full": "both", "cross_v0": "cross-channel,\nsegment fully\nhidden"}


def fig_swap(sw, name="fig4_swap"):
    """Context swap: R per cell for full CSDI, no feature attention and the positive control."""
    archs = (("base_s", COL["base"], "full CSDI"), ("nofeat_s", COL["abl"], "no feature attention"),
             ("contam_s", COL["anom"], "positive control C1"))
    short = {"none": "none", "temporal": "temp.", "cross": "cross", "full": "both", "cross_v0": "cross\n($v$=0)"}
    kinds = [k for k in KINDS if k in sw.kind.unique()]
    fig, axes = plt.subplots(1, len(kinds), figsize=(6.8, 2.45), sharey=True)
    axes = np.atleast_1d(axes)
    w = 0.27
    for ax, k in zip(axes, kinds):
        xs = np.arange(len(CELLS))
        for j, (pre, col, lab) in enumerate(archs):
            d = sw[(sw.kind == k) & sw.model.str.startswith(pre)]
            if not len(d):
                continue
            agg = d.groupby("cell").R.agg(["mean", "count"]).reindex(CELLS)
            x = xs + (j - 1) * w
            n = int(agg["count"].max())
            ax.bar(x, agg["mean"] - 1, w, bottom=1, color=col, label=f"{lab} ({n} seed{'s' if n > 1 else ''})")
            if n > 1:
                for ci, cell in enumerate(CELLS):
                    pts = d[d.cell == cell].R.values
                    ax.scatter(np.full(len(pts), x[ci]), pts, s=7, color="k", zorder=3, lw=0)
            else:
                dd = d.set_index("cell").reindex(CELLS)
                ax.errorbar(x, dd.R, yerr=[dd.R - dd.R_lo, dd.R_hi - dd.R], fmt="none", ecolor="k", lw=0.8,
                            capsize=1.5)
        ax.axhline(1, color="k", lw=0.6)
        ax.set_xticks(xs, [short[c] for c in CELLS], fontsize=8)
        ax.set_title(f"shared {k}")
    axes[0].set_ylabel("spread ratio $R$")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.09),
               columnspacing=1.2, handlelength=1.4)
    fig.tight_layout()
    savefig(fig, name)


# ----------------------------------------------------------------------------- training data
TRAIN_GROUPS = (("clean,\nlight-tailed", [f"base_s{i}" for i in range(5)], "probe"),
                ("C2: heavy-tailed\nnoise", ["tnoise_s0"], "probe"),
                ("C1: unlabeled\nanomalies", ["contam_s0"], "probe"),
                ("ETTh1\n(real data)", ["etth1_s0"], "etth1grid"))


def _training_panel(g, col, lo_c, hi_c, base, ylab, ylim, name, hidden_marks=False, chance=False):
    fig, ax = plt.subplots(figsize=(6.8, 2.55))
    w = 0.15
    for gi in (1, 2):
        ax.axvspan(gi - 0.47, gi + 0.47, color="#FFF4E0", zorder=0, lw=0)
    for gi, (lab, models, tag) in enumerate(TRAIN_GROUPS):
        for ki, k in enumerate(KINDS):
            x = gi + (ki - 2) * w
            d = g[(g.tag == tag) & g.model.isin(models) & (g.kind == k) & (g.m == 4)]
            d5, d0 = d[d.v == 0.5], d[d.v == 0]
            if not len(d5):
                continue
            ax.bar(x, d5[col].mean() - base, w, bottom=base, color=KIND_COL[k], label=k if gi == 0 else None,
                   zorder=2)
            if len(models) > 1:
                ax.scatter(np.full(len(d5), x), d5[col], s=7, color="k", zorder=3, lw=0)
            else:
                y = d5[col].iloc[0]
                ax.errorbar(x, y, yerr=[[y - d5[lo_c].iloc[0]], [d5[hi_c].iloc[0] - y]], fmt="none", ecolor="k",
                            lw=0.8, capsize=1.5, zorder=3)
            if hidden_marks:
                ax.scatter([x], [d0[col].mean()], marker="_", s=60, color="k", lw=1.2, zorder=4,
                           label="anomaly fully hidden ($v=0$)" if gi == 0 and ki == 0 else None)
    ax.axhline(base, color="k", lw=0.7)
    if chance:
        ax.text(3.47, base - 0.008, "chance", fontsize=8, va="top", ha="right")
    ax.set_ylabel(ylab)
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.5, len(TRAIN_GROUPS) - 0.5)
    ax.set_xticks(range(len(TRAIN_GROUPS)), [g_[0] for g_ in TRAIN_GROUPS], fontsize=9)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left", columnspacing=1.0, handlelength=1.2)
    props = (("anomalies in training?", ("no", "no", "yes", "possibly")),
             ("heavy-tailed noise?", ("no", "yes", "no", "yes")))
    for r, (q, vals) in enumerate(props):
        dy = -36 - 11 * r
        ax.annotate(q, xy=(-0.52, 0), xycoords=ax.get_xaxis_transform(), xytext=(0, dy),
                    textcoords="offset points", ha="right", va="center", fontsize=8)
        for gi, v in enumerate(vals):
            ax.annotate(v, xy=(gi, 0), xycoords=ax.get_xaxis_transform(), xytext=(0, dy),
                        textcoords="offset points", ha="center", va="center", fontsize=8.5,
                        weight="bold" if v == "yes" else "normal")
    fig.tight_layout()
    savefig(fig, name)


def fig_training(g):
    """Spread ratio R and matched AUROC by training distribution and anomaly type."""
    _training_panel(g, "R", "R_lo", "R_hi", 1.0, "spread ratio $R$", (0.85, 1.95), "fig_training_R",
                    hidden_marks=True)
    _training_panel(g, "sd_auroc", "sd_auroc_lo", "sd_auroc_hi", 0.5, "AUROC of the spread\nas anomaly score",
                    (0.35, 1.0), "fig_training_auroc", chance=True)


# ----------------------------------------------------------------------------- Fig 5
def fig_ensemble(en, g):
    """Aleatoric vs epistemic spread ratio and their matched AUROC."""
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), gridspec_kw=dict(width_ratios=[1, 1.35]))
    ax = axes[0]
    for src, mk in (("probe", "o"), ("swap", "s")):
        d = en[en.source == src]
        for k in KINDS:
            s_ = d[d.kind == k]
            if not len(s_):
                continue
            ax.errorbar(s_.R_ale, s_.R_epi, xerr=[s_.R_ale - s_.R_ale_lo, s_.R_ale_hi - s_.R_ale],
                        yerr=[s_.R_epi - s_.R_epi_lo, s_.R_epi_hi - s_.R_epi], fmt=mk, ms=4.5,
                        color=KIND_COL[k], ecolor="0.75", elinewidth=0.7,
                        label=k if src == "probe" else None)
    ax.axhline(1, color="k", lw=0.5)
    ax.axvline(1, color="k", lw=0.5)
    ax.set_yscale("log")
    ax.set_yticks([1, 1.5, 2, 3, 4, 6], ["1", "1.5", "2", "3", "4", "6"])
    ax.minorticks_off()
    ax.set_xlim(0.9, 1.1)
    ax.set_xticks([0.9, 0.95, 1.0, 1.05, 1.1], ["0.90", "0.95", "1.00", "1.05", "1.10"])
    ax.set_xlabel("within-model ratio $R_{\\mathrm{ale}}$")
    ax.set_ylabel("across-seed ratio $R_{\\mathrm{epi}}$")
    ax.set_title("(a) aleatoric vs. epistemic")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right", handletextpad=0.2, borderaxespad=0.1)
    ax = axes[1]
    d = en[(en.source == "probe") & (en.v == 0.5)].set_index("kind").reindex(KINDS)
    e = g[(g.tag == "probe") & (g.model.str.match(r"base_s\d")) & (g.v == 0.5)].groupby("kind").abs_err_auroc.mean()
    xs = np.arange(len(KINDS))
    w = 0.2
    for i, (sc, col, lab) in enumerate((("ale", SCORE_COL["sd"], "within-model sd"),
                                        ("epi", COL["anom"], "across-seed sd"),
                                        ("tot", COL["abl"], "ensemble sd"))):
        y = d[f"{sc}_auroc"]
        ax.bar(xs + (i - 1.5) * w, y, w, color=col, label=lab, yerr=[y - d[f"{sc}_auroc_lo"], d[f"{sc}_auroc_hi"] - y],
               capsize=1, error_kw=dict(lw=0.7))
    ax.bar(xs + 1.5 * w, e.reindex(KINDS), w, color=SCORE_COL["abs_err"], label="$|$error$|$")
    ax.axhline(0.5, color="k", lw=0.6)
    ax.set_ylim(0.35, 1.08)
    ax.set_xticks(xs, ["spike", "level", "freq.", "var.", "ampl."], fontsize=8.5)
    ax.set_ylabel("matched AUROC")
    ax.set_title("(b) spread as an anomaly score, $v=0.5$")
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left", columnspacing=0.8, handlelength=1.2)
    fig.tight_layout()
    savefig(fig, "fig5_ensemble")


# ----------------------------------------------------------------------------- Fig 6
def fig_factors(g, cal):
    """R and anomalous coverage across the E2-E5 factors."""
    def pick(tag, model="base_s0"):
        return g[(g.tag == tag) & (g.model == model) & (g.v == 0.5) & (g.m == 4)]

    panels = []
    panels.append(("missing rate / mask shape",
                   [("scatter .3", pick("probe")), ("scatter .5", pick("e2_scatter_r0.5")),
                    ("block .3", pick("e2_block_r0.3")), ("block .5", pick("e2_block_r0.5"))]))
    panels.append(("anomaly length L",
                   [("L=6", pick("e3_L6")), ("L=12", pick("probe")), ("L=24", pick("e3_L24"))]))
    panels.append(("reverse steps",
                   [("50", pick("probe")), ("20", pick("e4_steps20")), ("10", pick("e4_steps10")),
                    ("5", pick("e4_steps5")), ("DDIM 10", pick("e4_ddim10"))]))
    panels.append(("training-set size",
                   [("n=1k", pick("probe", "n1000_s0")), ("n=5k", pick("probe")),
                    ("n=20k", pick("probe", "n20000_s0"))]))
    fig, axes = plt.subplots(2, len(panels), figsize=(11, 4.6), sharey="row",
                             gridspec_kw=dict(width_ratios=[len(p[1]) for p in panels]))
    for j, (title, items) in enumerate(panels):
        labels = [lab for lab, _ in items]
        for r, col in enumerate(("R", "cov90_anom")):
            ax = axes[r, j]
            for k in KINDS:
                ys, lo, hi = [], [], []
                for _, d in items:
                    d = d[d.kind == k]
                    ys.append(d[col].iloc[0] if len(d) else np.nan)
                    lo.append(d[f"{col}_lo"].iloc[0] if len(d) else np.nan)
                    hi.append(d[f"{col}_hi"].iloc[0] if len(d) else np.nan)
                ys, lo, hi = map(np.array, (ys, lo, hi))
                x = np.arange(len(items)) + (KINDS.index(k) - 2) * 0.08
                ax.errorbar(x, ys, yerr=[ys - lo, hi - ys], color=KIND_COL[k], marker="o", ms=3, lw=1,
                            capsize=1.5, label=k)
            if col == "R":
                ax.axhline(1, color="k", lw=0.6)
                ax.set_ylim(0.8, 1.12)
                ax.set_title(title)
            else:
                clean = [d.cov90_clean.mean() if len(d) else np.nan for _, d in items]
                ax.plot(range(len(items)), clean, color="k", ls=":", label="clean twin")
                ax.axhline(NOMINAL90[16], color="k", lw=0.6, label="nominal (S = 16)")
                ax.set_ylim(0, 1)
                ax.set_xticks(range(len(items)), labels, rotation=25, fontsize=7.5)
            if j == 0:
                ax.set_ylabel("spread ratio $R$" if col == "R" else "coverage of anomalous truths")
            if r == 0:
                ax.set_xticks(range(len(items)), [])
    axes[0, 0].legend(frameon=False, fontsize=6.5, ncol=2, loc="lower left")
    h, lab = axes[1, 0].get_legend_handles_labels()
    keep = [i for i, l in enumerate(lab) if l in ("clean twin", "nominal (S = 16)")]
    axes[1, 0].legend([h[i] for i in keep], [lab[i] for i in keep], frameon=False, fontsize=6.5,
                      loc="upper left", bbox_to_anchor=(0, 0.72))
    fig.tight_layout()
    savefig(fig, "fig6_factors")


# ----------------------------------------------------------------------------- Fig 7
def fig_deploy(dp):
    mags = sorted(dp.m.unique())
    fig, axes = plt.subplots(1, len(mags), figsize=(9, 3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, mags):
        d = dp[(dp.m == m) & (dp.model == "base_s0")].set_index("kind").reindex(KINDS)
        xs = np.arange(len(KINDS))
        for i, sc in enumerate(("abs_err", "sd", "z", "lin_err")):
            y = d[f"{sc}_auprc"]
            ax.bar(xs + (i - 1.5) * 0.2, y, 0.2, color=SCORE_COL[sc], label=SCORE_LAB[sc],
                   yerr=[y - d[f"{sc}_auprc_lo"], d[f"{sc}_auprc_hi"] - y], capsize=1, error_kw=dict(lw=0.6))
        ax.scatter(xs, d.base_rate, marker="_", s=200, color="k", label="base rate", zorder=3)
        ax.set_xticks(xs, KINDS, rotation=20)
        ax.set_title(f"m = {m:g}σ")
    axes[0].set_ylabel("point-wise AUPRC (no point-adjust)")
    h, lab = axes[-1].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=7.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    savefig(fig, "fig7_deploy")


# ----------------------------------------------------------------------------- Fig 8
def fig_etth1(g, sw):
    e = g[g.tag == "etth1grid"]
    if e is None or not len(e):
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.1), gridspec_kw=dict(width_ratios=[1.4, 1]))
    ax = axes[0]
    xs = np.arange(len(KINDS))
    for i, (model, v, col, lab) in enumerate((("etth1_s0", 0.0, COL["null"], "v = 0"),
                                             ("etth1_s0", 0.5, COL["base"], "v = 0.5"))):
        d = e[(e.model == model) & (e.v == v)].set_index("kind").reindex(KINDS)
        ax.bar(xs + (i - 0.5) * 0.36, d.R - 1, 0.36, bottom=1, color=col, label=lab,
               yerr=[d.R - d.R_lo, d.R_hi - d.R], capsize=1.5, error_kw=dict(lw=0.6))
    ax.axhline(1, color="k", lw=0.6)
    ax.set_xticks(xs, KINDS, rotation=15)
    ax.set_ylabel("spread ratio $R$")
    ax.set_title("(a) ETTh1, single-channel anomalies, m = 4")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    s = sw[sw.model.str.startswith("etth1")]
    kinds = list(s.kind.unique())
    cells = ["none", "temporal", "cross", "full", "cross_v0"]
    xs = np.arange(len(cells))
    for i, (model, col, lab) in enumerate((("etth1_s0", COL["base"], "full CSDI"),
                                          ("etth1_nofeat_s0", COL["abl"], "no feature attention"))):
        for kk, k in enumerate(kinds):
            d = s[(s.model == model) & (s.kind == k)].set_index("cell").reindex(cells)
            off = (i - 0.5) * 0.36 + (kk - 0.5) * 0.16
            ax.errorbar(xs + off, d.R, yerr=[d.R - d.R_lo, d.R_hi - d.R], fmt="o" if kk == 0 else "s", ms=3.5,
                        color=col, capsize=1.5, lw=0.8, label=f"{lab}, {k}")
    ax.axhline(1, color="k", lw=0.6)
    ax.set_xticks(xs, [CELL_LAB[c].replace("\n", " ") for c in cells], rotation=25, fontsize=6.5)
    ax.set_title("(b) ETTh1 context swap, shared anomaly, v = 0.5")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    savefig(fig, "fig8_etth1")


if __name__ == "__main__":
    setup()
    g, sw, en, dp, cal = tab("grid"), tab("swap"), tab("ensemble"), tab("deploy"), tab("calib")
    jobs = dict(visibility=lambda: fig_visibility(g), coverage=lambda: fig_coverage_auc(g),
                swap=lambda: fig_swap(sw),
                ensemble=lambda: fig_ensemble(en, g), factors=lambda: fig_factors(g, cal),
                deploy=lambda: fig_deploy(dp), etth1=lambda: fig_etth1(g, sw),
                training=lambda: fig_training(g), visibility_all=lambda: fig_visibility_all(g))
    for name in (sys.argv[1:] or jobs):
        try:
            jobs[name]()
        except Exception as e:
            print(f"[skip {name}] {type(e).__name__}: {e}")
