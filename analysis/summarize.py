"""Aggregate point-level results (results/*.parquet) into condition-level tables (results/tables/).

python analysis/summarize.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from csdiu.metrics import _boot, matched_auc, spread_ratio, summarize

RES = ROOT / "results"
TAB = RES / "tables"
TAB.mkdir(parents=True, exist_ok=True)


def read(pattern):
    frames = []
    for f in sorted(RES.glob(pattern)):
        tag, model = f.stem.split("__")
        df = pd.read_parquet(f)
        df["tag"], df["model"] = tag, model
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else None


def save(df, name):
    if df is None or not len(df):
        return
    df.to_csv(TAB / f"{name}.csv", index=False)
    print(f"== {name} ({len(df)} rows)")


def grid_tables():
    """Condition-level tables for the grid runs."""
    out = []
    for pat in ("e1__*", "probe__*", "e2_*", "e3_*", "e4_*", "etth1grid__*"):
        df = read(pat + ".parquet")
        if df is None:
            continue
        by = ["tag", "model", "kind", "m", "v", "rate", "shape"]
        out.append(summarize(df, by, n_boot=500))
    return pd.concat(out, ignore_index=True) if out else None


def swap_table():
    df = read("swap__*.parquet")
    if df is None:
        return None
    return summarize(df, ["model", "kind", "m", "v", "cell"], n_boot=500, with_auc=False)


def ensemble_table():
    """Aleatoric vs epistemic spread ratios across the 5 base seeds."""
    rows = []
    for pat, keys in (("swap__base_s*.parquet", ["kind", "m", "v", "cell"]),
                      ("probe__base_s*.parquet", ["kind", "m", "v"])):
        df = read(pat)
        if df is None or df.model.nunique() < 2:
            continue
        df = df[df.set == "A"]
        S = int(df.n_samples.iloc[0]) if "n_samples" in df else 16
        pk = keys + ["window", "chan", "t"]
        g = df.groupby(pk)
        ale2_a = g.sd_anom.apply(lambda s: np.mean(s**2))
        ale2_c = g.sd_clean.apply(lambda s: np.mean(s**2))
        floor = 1e-6
        agg = pd.DataFrame({
            "ale_anom": np.sqrt(ale2_a), "ale_clean": np.sqrt(ale2_c),
            "epi_anom": np.sqrt(np.maximum(g.mean_anom.var(ddof=1) - ale2_a / S, floor)),
            "epi_clean": np.sqrt(np.maximum(g.mean_clean.var(ddof=1) - ale2_c / S, floor)),
            "n_models": g.model.nunique(),
        }).reset_index()
        agg["tot_anom"] = np.sqrt(agg.ale_anom**2 + agg.epi_anom**2)
        agg["tot_clean"] = np.sqrt(agg.ale_clean**2 + agg.epi_clean**2)
        for key, sub in agg.groupby(keys):
            r = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
            r["n_models"] = int(sub.n_models.min())
            r["R_ale"], r["R_ale_lo"], r["R_ale_hi"] = spread_ratio(sub, 500, "ale_anom", "ale_clean")
            r["R_epi"], r["R_epi_lo"], r["R_epi_hi"] = spread_ratio(sub, 500, "epi_anom", "epi_clean")
            r["R_tot"], r["R_tot_lo"], r["R_tot_hi"] = spread_ratio(sub, 500, "tot_anom", "tot_clean")
            for sc in ("ale", "epi", "tot"):
                a = matched_auc(sub, sc, n_boot=200)
                r[f"{sc}_auroc"], r[f"{sc}_auroc_lo"], r[f"{sc}_auroc_hi"] = a["auroc"], a["auroc_lo"], a["auroc_hi"]
            r["epi_share_clean"] = float(np.mean(sub.epi_clean**2) / np.mean(sub.epi_clean**2 + sub.ale_clean**2))
            r["epi_share_anom"] = float(np.mean(sub.epi_anom**2) / np.mean(sub.epi_anom**2 + sub.ale_anom**2))
            r["source"] = pat.split("__")[0]
            rows.append(r)
    return pd.DataFrame(rows)


def deploy_table():
    df = read("deploy__*.parquet")
    if df is None:
        return None
    rows = []
    for (model, kind, m), g in df.groupby(["model", "kind", "m"]):
        r = dict(model=model, kind=kind, m=m, base_rate=g.label.mean())
        for sc in ("abs_err", "sd", "z", "lin_err"):
            by_w = {w: (s.label.to_numpy(), s[sc].to_numpy()) for w, s in g.groupby("window")}
            for name, fn in (("auprc", average_precision_score), ("auroc", roc_auc_score)):
                def stat(ws, fn=fn, by_w=by_w):
                    return fn(np.concatenate([by_w[w][0] for w in ws]),
                              np.concatenate([by_w[w][1] for w in ws]))
                est, lo, hi = _boot(np.array(list(by_w)), stat, 200)
                r[f"{sc}_{name}"], r[f"{sc}_{name}_lo"], r[f"{sc}_{name}_hi"] = est, lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


def calib_table():
    frames = []
    for f in sorted(RES.glob("calib*__*.csv")):
        tag, model = f.stem.split("__")
        d = pd.read_csv(f)
        d["tag"], d["model"] = tag, model
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else None


def training_table():
    import json
    rows = []
    for f in sorted((ROOT / "checkpoints").glob("*.json")):
        meta = json.loads(f.read_text())
        h = meta["history"]
        best = min(h, key=lambda r: r["val_loss"])
        rows.append(dict(model=f.stem, n_params=meta["n_params"], **{k: meta["args"][k] for k in
                         ("dataset", "noise", "n_train", "iters", "no_feature_attn", "seed")},
                         best_iter=best["iter"], best_val=best["val_loss"], final_val=h[-1]["val_loss"],
                         minutes=h[-1]["sec"] / 60))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    which = sys.argv[1:] or ["training", "calib", "grid", "swap", "ensemble", "deploy"]
    fns = dict(training=training_table, calib=calib_table, grid=grid_tables, swap=swap_table,
               ensemble=ensemble_table, deploy=deploy_table)
    for w in which:
        save(fns[w](), w)
