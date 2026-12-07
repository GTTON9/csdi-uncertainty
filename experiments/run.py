"""Run one evaluation of a trained model and save point-level results to results/.

Sub-commands:
  calib   calibration on clean windows
  grid    anomaly type x magnitude x visibility, paired with clean twins
  swap    2x2 context swap with shared anomalies
  deploy  detection with complementary masks

python experiments/run.py grid --model base_s0 --tag e1 --mags 1 2 4 --vis 0 0.25 0.5 0.75
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csdiu import anomalies as an
from csdiu import data, paired
from csdiu.model import CSDI


def load(name, n_samples, steps, ddim):
    m = CSDI.load(ROOT / "checkpoints" / f"{name}.pt")
    sc = data.Scaler(np.array(m.meta["scaler_mean"]), np.array(m.meta["scaler_std"]))
    return m, paired.Evaluator(m, sc, n_samples, steps, ddim)


def testset(a):
    if a.dataset == "etth1":
        return paired.etth1_testset(ROOT / "data" / "ETTh1.csv", L=a.L)
    return paired.synthetic_testset(a.n_windows, noise=a.noise, L=a.L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["calib", "grid", "swap", "deploy"])
    p.add_argument("--model", required=True)
    p.add_argument("--tag", default=None)
    p.add_argument("--dataset", default="synthetic", choices=["synthetic", "etth1"])
    p.add_argument("--noise", default="gaussian")
    p.add_argument("--n-windows", type=int, default=200)
    p.add_argument("--n-samples", type=int, default=32)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--ddim", action="store_true")
    p.add_argument("--kinds", nargs="+", default=list(an.TYPES))
    p.add_argument("--mags", nargs="+", type=float, default=[4.0])
    p.add_argument("--vis", nargs="+", type=float, default=[0.0, 0.5])
    p.add_argument("--rate", type=float, default=0.3)
    p.add_argument("--shape", default="scatter")
    p.add_argument("--scope", default="single")
    p.add_argument("--L", type=int, default=12)
    p.add_argument("--rates", nargs="+", type=float, default=[0.1, 0.3, 0.5], help="calib only")
    p.add_argument("--shapes", nargs="+", default=["scatter", "block"], help="calib only")
    a = p.parse_args()

    tag = a.tag or a.cmd
    t0 = time.time()
    _, ev = load(a.model, a.n_samples, a.steps, a.ddim)
    ts = testset(a)
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    log(f"{a.cmd} model={a.model} tag={tag} windows={ts.shape} S={a.n_samples} steps={a.steps or 50}")
    out = ROOT / "results" / f"{tag}__{a.model}"
    if a.cmd == "calib":
        df = paired.calibration(ev, ts, a.rates, a.shapes, tag=tag)
        df.to_csv(out.parent / (out.name + ".csv"), index=False)
        print(df.round(4).to_string())
    elif a.cmd == "grid":
        df = paired.grid(ev, ts, a.kinds, a.mags, a.vis, a.rate, a.shape, a.scope, tag, log)
        df.to_parquet(out.parent / (out.name + ".parquet"))
    elif a.cmd == "swap":
        df = paired.context_swap(ev, ts, a.kinds, a.mags[0], tag=tag, progress=log)
        df.to_parquet(out.parent / (out.name + ".parquet"))
    elif a.cmd == "deploy":
        df = paired.deployment(ev, ts, a.kinds, a.mags, tag, log)
        df.to_parquet(out.parent / (out.name + ".parquet"))
    log("done")


if __name__ == "__main__":
    main()
