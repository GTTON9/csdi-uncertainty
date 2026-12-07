"""Point-level summaries of posterior samples and window-level metrics (bootstrap CIs over windows)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def point_stats(samples: np.ndarray, truth: np.ndarray, sel: np.ndarray) -> dict[str, np.ndarray]:
    """Per-point summaries (mean, sd, error, coverage, CRPS) at the selected points."""
    w, c, t = np.nonzero(sel)
    s = samples[w, :, c, t]
    y = truth[w, c, t]
    S = s.shape[1]
    srt = np.sort(s, axis=1)
    med = np.median(srt, axis=1)
    sd = s.std(axis=1, ddof=1)
    q = np.quantile(srt, [0.05, 0.25, 0.75, 0.95], axis=1)
    err = np.abs(med - y)
    i = np.arange(1, S + 1)
    e_xx = 2.0 / S**2 * (srt * (2 * i - S - 1)).sum(axis=1)
    crps = np.abs(s - y[:, None]).mean(axis=1) - 0.5 * e_xx
    return dict(window=w, chan=c, t=t, mean=s.mean(axis=1), sd=sd, median=med, abs_err=err,
                z=err / np.maximum(sd, 1e-8), cov50=(y >= q[1]) & (y <= q[2]),
                cov90=(y >= q[0]) & (y <= q[3]), crps=crps)


# ----------------------------------------------------------------------------- aggregation
def _boot(windows: np.ndarray, stat, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    u = np.unique(windows)
    est = stat(u)
    reps = np.array([stat(rng.choice(u, len(u), replace=True)) for _ in range(n_boot)])
    reps = reps[np.isfinite(reps)]
    return est, np.quantile(reps, 0.025), np.quantile(reps, 0.975)


def spread_ratio(df: pd.DataFrame, n_boot=1000, col_a="sd_anom", col_c="sd_clean"):
    """Paired spread ratio R with a bootstrap CI over windows."""
    g = df.groupby("window")[[col_a, col_c]].mean()
    lr = np.log(g[col_a] / g[col_c])
    lr_by_w = dict(zip(g.index.values, lr.values))

    def stat(ws):
        return float(np.exp(np.mean([lr_by_w[w] for w in ws])))

    return _boot(g.index.values, stat, n_boot)


def matched_auc(df: pd.DataFrame, score: str, n_boot=300):
    """Matched AUROC / AUPRC: anomalous points vs the same positions in the clean twin."""
    by_w = {w: (g[f"{score}_anom"].to_numpy(), g[f"{score}_clean"].to_numpy())
            for w, g in df.groupby("window")}

    def compute(ws, fn):
        a = np.concatenate([by_w[w][0] for w in ws])
        c = np.concatenate([by_w[w][1] for w in ws])
        y = np.r_[np.ones(len(a)), np.zeros(len(c))]
        return fn(y, np.r_[a, c])

    out = {}
    for name, fn in [("auroc", roc_auc_score), ("auprc", average_precision_score)]:
        est, lo, hi = _boot(np.array(list(by_w)), lambda ws: compute(ws, fn), n_boot)
        out.update({name: est, f"{name}_lo": lo, f"{name}_hi": hi})
    return out


def coverage(df: pd.DataFrame, col: str, n_boot=1000):
    g = df.groupby("window")[col].agg(["sum", "count"])
    d = dict(zip(g.index.values, zip(g["sum"].values, g["count"].values)))

    def stat(ws):
        s = sum(d[w][0] for w in ws)
        n = sum(d[w][1] for w in ws)
        return s / n

    return _boot(g.index.values, stat, n_boot)


def summarize(df: pd.DataFrame, by: list[str], n_boot=500, with_auc=True) -> pd.DataFrame:
    """One row of metrics per condition."""
    rows = []
    for key, g in df.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key))
        a = g[g.set == "A"]
        nb = g[g.set == "near"]
        r["n_windows"] = a.window.nunique()
        r["R"], r["R_lo"], r["R_hi"] = spread_ratio(a, n_boot)
        if len(nb):
            r["R_near"], r["R_near_lo"], r["R_near_hi"] = spread_ratio(nb, n_boot)
        r["cov90_anom"], r["cov90_anom_lo"], r["cov90_anom_hi"] = coverage(a, "cov90_anom", n_boot)
        r["cov90_clean"], r["cov90_clean_lo"], r["cov90_clean_hi"] = coverage(a, "cov90_clean", n_boot)
        r["crps_anom"], r["crps_clean"] = a.crps_anom.mean(), a.crps_clean.mean()
        r["err_anom"], r["err_clean"] = a.abs_err_anom.mean(), a.abs_err_clean.mean()
        r["sd_anom"], r["sd_clean"] = a.sd_anom.mean(), a.sd_clean.mean()
        if with_auc:
            for sc in ("abs_err", "sd", "z"):
                m = matched_auc(a, sc, n_boot=min(n_boot, 200))
                r.update({f"{sc}_{k}": v for k, v in m.items()})
        rows.append(r)
    return pd.DataFrame(rows)
