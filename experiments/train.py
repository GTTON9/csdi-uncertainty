"""Train one CSDI model on anomaly-free windows.

python experiments/train.py --name base_s0 --seed 0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csdiu import anomalies, data
from csdiu.model import CSDI, CSDIConfig

TRAIN_DATA_SEED, VAL_DATA_SEED = 1001, 2002


def load_training_data(dataset: str, n_train: int, noise: str, contaminate: float = 0.0):
    if dataset == "synthetic":
        tr = data.generate(n_train, TRAIN_DATA_SEED, noise)
        va = data.generate(500, VAL_DATA_SEED, noise)
        if contaminate > 0:
            return (anomalies.contaminate(tr, contaminate, TRAIN_DATA_SEED + 7),
                    anomalies.contaminate(va, contaminate, VAL_DATA_SEED + 7))
        return tr.x, va.x
    if dataset == "etth1":
        x_tr, x_va, _, _ = data.load_etth1(ROOT / "data" / "ETTh1.csv")
        return x_tr, x_va
    raise ValueError(dataset)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dataset", default="synthetic", choices=["synthetic", "etth1"])
    p.add_argument("--noise", default="gaussian", choices=["gaussian", "t"])
    p.add_argument("--n-train", type=int, default=5000)
    p.add_argument("--iters", type=int, default=10000)
    p.add_argument("--no-feature-attn", action="store_true")
    p.add_argument("--contaminate", type=float, default=0.0,
                   help="share of training windows with an injected anomaly (positive control)")
    a = p.parse_args()

    x_tr, x_va = load_training_data(a.dataset, a.n_train, a.noise, a.contaminate)
    scaler = data.Scaler.fit(x_tr)
    cfg = CSDIConfig(n_features=x_tr.shape[1], no_feature_attn=a.no_feature_attn)
    model = CSDI(cfg)
    print(f"[{a.name}] {a.dataset} n_train={len(x_tr)} noise={a.noise} params={model.n_params()} "
          f"device={model.device}", flush=True)
    model.fit(scaler.transform(x_tr).astype(np.float32), scaler.transform(x_va).astype(np.float32),
              n_iters=a.iters, seed=a.seed, log=lambda s: print(s, flush=True))
    model.save(ROOT / "checkpoints" / f"{a.name}.pt",
               extra=dict(args=vars(a), scaler_mean=scaler.mean.tolist(), scaler_std=scaler.std.tolist()))
    print(f"[{a.name}] saved", flush=True)


if __name__ == "__main__":
    main()
