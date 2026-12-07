"""Paired-counterfactual evaluation: each anomalous window is scored against its clean twin under the same mask."""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import anomalies as an
from . import data, masks
from .metrics import point_stats
from .model import CSDI


def stable_seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2**31)


@dataclass
class TestSet:
    """Clean test windows plus what is needed to inject anomalies."""
    x: np.ndarray
    placement: an.Placement
    noise_sd: np.ndarray
    shared: np.ndarray | None = None
    shared_amp: np.ndarray | None = None
    shared_phase: np.ndarray | None = None
    name: str = "synthetic"

    @property
    def shape(self):
        return self.x.shape

    def anomaly(self, kind, m, scope="single", seed=0):
        return an.inject(kind, m, self.placement, self.x, self.noise_sd, scope, seed, self.shared,
                         self.shared_amp, self.shared_phase, data.SHARED_PERIOD)

    def seglen(self, kind):
        return np.array([an.segment_length(kind, int(L)) for L in self.placement.length])


def synthetic_testset(n=200, seed=3003, noise="gaussian", L=12) -> TestSet:
    comp = data.generate(n, seed, noise)
    K, T = comp.x.shape[1:]
    pl = an.make_placement(n, K, T, L, seed + 1)
    amp = comp.amp[:, None] * np.asarray(data.LOADINGS)[None, :]
    return TestSet(comp.x, pl, np.full(K, data.SIGMA), comp.shared, amp, comp.phase, "synthetic")


class Evaluator:
    """Model + scaler; caches clean-twin samples per mask."""

    def __init__(self, model: CSDI, scaler: data.Scaler, n_samples=32, steps=None, ddim=False):
        self.model, self.scaler = model, scaler
        self.S, self.steps, self.ddim = n_samples, steps, ddim
        self._cache = {}

    def sample(self, x_raw, cond, seed):
        xs = self.scaler.transform(x_raw).astype(np.float32)
        smp = self.model.sample(xs, cond, self.S, self.steps, self.ddim, seed=seed)
        return self.scaler.inverse(smp)

    def clean(self, ts: TestSet, cond, key):
        if key not in self._cache:
            self._cache[key] = self.sample(ts.x, cond, stable_seed("clean", *key))
        return self._cache[key]

    def paired(self, ts: TestSet, x_in, truth, cond, sel_a, sel_near, clean_key, seed, meta: dict):
        """Score the anomalous run against its clean twin at the selected points."""
        smp_c = self.clean(ts, cond, clean_key)
        smp_a = self.sample(x_in, cond, seed)
        frames = []
        for set_name, sel in (("A", sel_a), ("near", sel_near)):
            if sel is None or not sel.any():
                continue
            pa = point_stats(smp_a, truth, sel)
            pc = point_stats(smp_c, ts.x, sel)
            df = pd.DataFrame({"window": pa["window"], "chan": pa["chan"], "t": pa["t"], "set": set_name})
            for k in ("mean", "sd", "abs_err", "z", "cov50", "cov90", "crps"):
                df[f"{k}_anom"] = pa[k]
                df[f"{k}_clean"] = pc[k]
            frames.append(df)
        out = pd.concat(frames, ignore_index=True)
        for k, v in meta.items():
            out[k] = v
        out["n_samples"] = self.S
        return out


def grid(ev: Evaluator, ts: TestSet, kinds, mags, vis, rate=0.3, shape="scatter", scope="single",
         tag="", progress=print) -> pd.DataFrame:
    """Anomaly type x magnitude x visibility, paired with clean twins."""
    n, K, T = ts.shape
    bg = masks.background_mask(n, K, T, rate, shape, stable_seed("bg", tag, rate, shape))
    pl = ts.placement
    tgt = np.zeros((n, K, T), dtype=bool)
    tgt[np.arange(n), pl.target, :] = True
    out = []
    for v in vis:
        for kind in kinds:
            L = ts.seglen(kind)
            cond = masks.segment_mask(bg, pl.t0, L, pl.target, v, stable_seed("vis", tag, v, kind))
            near = masks.near_mask(pl.t0, L, pl.target, K, T) & (cond == 0)
            for m in mags:
                delta, label = ts.anomaly(kind, m, scope, seed=stable_seed("inj", kind, m, scope))
                sel_a = label & tgt & (cond == 0)
                x_in = ts.x + delta
                out.append(ev.paired(ts, x_in, x_in, cond, sel_a, near, (tag, v, kind, rate, shape),
                                     stable_seed("anom", tag, v, kind, m, scope),
                                     dict(kind=kind, m=m, v=v, scope=scope, rate=rate, shape=shape)))
                progress(f"    {tag} v={v} {kind} m={m}")
    return pd.concat(out, ignore_index=True)


def context_swap(ev: Evaluator, ts: TestSet, kinds, m, v=0.5, rate=0.3, tag="swap", progress=print):
    """2x2 context swap: which observed context carries the anomaly's footprint."""
    n, K, T = ts.shape
    pl = ts.placement
    bg = masks.background_mask(n, K, T, rate, "scatter", stable_seed("bg", tag, rate))
    tgt = np.zeros((n, K, T), dtype=bool)
    tgt[np.arange(n), pl.target, :] = True
    out = []
    for kind in kinds:
        L = ts.seglen(kind)
        delta, label = ts.anomaly(kind, m, "shared", seed=stable_seed("inj", kind, m, "shared"))
        truth = ts.x + delta
        for vv, cells in ((v, ("full", "temporal", "cross", "none")), (0.0, ("cross_v0",))):
            cond = masks.segment_mask(bg, pl.t0, L, pl.target, vv, stable_seed("vis", tag, vv, kind))
            near = masks.near_mask(pl.t0, L, pl.target, K, T) & (cond == 0)
            sel_a = label & tgt & (cond == 0)
            obs = cond > 0
            for cell in cells:
                d = delta.copy()
                if cell in ("temporal", "none"):
                    d[~tgt] = 0.0
                if cell in ("cross", "none"):
                    d[tgt & obs] = 0.0
                x_in = ts.x + d
                out.append(ev.paired(ts, x_in, truth, cond, sel_a, near, (tag, vv, kind, rate),
                                     stable_seed("anom", tag, kind, m, cell),
                                     dict(kind=kind, m=m, v=vv, cell=cell, scope="shared")))
                progress(f"    {tag} {kind} {cell}")
    return pd.concat(out, ignore_index=True)


def calibration(ev: Evaluator, ts: TestSet, rates=(0.1, 0.3, 0.5), shapes=("scatter", "block"), tag="cal"):
    """Coverage, CRPS and MAE on clean windows, plus a linear-interpolation baseline."""
    n, K, T = ts.shape
    rows = []
    for shape in shapes:
        for r in rates:
            cond = masks.background_mask(n, K, T, r, shape, stable_seed("calbg", tag, r, shape))
            smp = ev.sample(ts.x, cond, stable_seed("cal", tag, r, shape))
            ps = point_stats(smp, ts.x, cond == 0)
            lin = linear_interp(ts.x, cond)
            lin_err = np.abs(lin - ts.x)[cond == 0]
            rows.append(dict(rate=r, shape=shape, n_points=len(ps["sd"]), cov50=ps["cov50"].mean(),
                             cov90=ps["cov90"].mean(), crps=ps["crps"].mean(), mae=ps["abs_err"].mean(),
                             mae_linear=lin_err.mean(), mean_sd=ps["sd"].mean()))
    return pd.DataFrame(rows)


def linear_interp(x, cond):
    """Linear interpolation from observed points (baseline imputer)."""
    out = np.empty_like(x)
    n, K, T = x.shape
    t = np.arange(T)
    for i in range(n):
        for c in range(K):
            o = cond[i, c] > 0
            out[i, c] = np.interp(t, t[o], x[i, c, o]) if o.any() else x[i, c].mean() * 0
    return out


def deployment(ev: Evaluator, ts: TestSet, kinds, mags, tag="deploy", progress=print):
    """Realistic detector: complementary masks hide every point exactly once."""
    n, K, T = ts.shape
    cms = masks.complementary_masks(K, T)
    rows = []
    for kind in kinds:
        for m in mags:
            delta, label = ts.anomaly(kind, m, "single", seed=stable_seed("inj", kind, m, "single"))
            x = ts.x + delta
            sd = np.zeros_like(x)
            err = np.zeros_like(x)
            lin_err = np.zeros_like(x)
            for j, cm in enumerate(cms):
                cond = np.broadcast_to(cm, x.shape).astype(np.float32).copy()
                smp = ev.sample(x, cond, stable_seed(tag, kind, m, j))
                hid = cond == 0
                sd[hid] = smp.std(axis=1, ddof=1)[hid]
                err[hid] = np.abs(np.median(smp, axis=1) - x)[hid]
                lin_err[hid] = np.abs(linear_interp(x, cond) - x)[hid]
            rows.append(pd.DataFrame(dict(window=np.repeat(np.arange(n), K * T), label=label.ravel(),
                                          sd=sd.ravel(), abs_err=err.ravel(),
                                          z=(err / np.maximum(sd, 1e-8)).ravel(),
                                          lin_err=lin_err.ravel(), kind=kind, m=m)))
            progress(f"    {tag} {kind} m={m}")
    return pd.concat(rows, ignore_index=True)


def etth1_testset(path, seed=4004, L=12) -> TestSet:
    """ETTh1 test windows; magnitude unit per channel estimated on the training split."""
    x_tr, _, x_te, _ = data.load_etth1(path)
    n, K, T = x_te.shape
    noise_sd = np.diff(x_tr, axis=-1).std(axis=(0, 2)) / np.sqrt(2)
    pl = an.make_placement(n, K, T, L, seed)
    return TestSet(x_te, pl, noise_sd, name="etth1")
