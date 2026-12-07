"""CSDI model: the PyPOTS _CSDI core with our own training and batched sampling loop."""
from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from pypots.imputation.csdi.core import _CSDI

from .masks import training_mask


@dataclass
class CSDIConfig:
    n_features: int = 4
    n_layers: int = 4
    n_heads: int = 4
    n_channels: int = 32
    d_time_embedding: int = 128
    d_feature_embedding: int = 16
    d_diffusion_embedding: int = 128
    n_diffusion_steps: int = 50
    schedule: str = "quad"
    beta_start: float = 1e-4
    beta_end: float = 0.5
    no_feature_attn: bool = False


def device_default() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _identity_feature(y, base_shape):
    return y


class CSDI:
    def __init__(self, cfg: CSDIConfig, device=None):
        self.cfg = cfg
        self.device = device or device_default()
        self.core = _CSDI(
            cfg.n_features, cfg.n_layers, cfg.n_heads, cfg.n_channels, cfg.d_time_embedding,
            cfg.d_feature_embedding, cfg.d_diffusion_embedding, False, cfg.n_diffusion_steps,
            cfg.schedule, cfg.beta_start, cfg.beta_end,
        )
        if cfg.no_feature_attn:
            for layer in self.core.backbone.diff_model.residual_layers:
                layer.forward_feature = _identity_feature
                del layer.feature_layer
        self.core.to(self.device)
        self.alpha_bar = np.asarray(self.core.backbone.alpha, dtype=np.float64)
        self.history: list[dict] = []

    # ------------------------------------------------------------------ helpers
    def n_params(self) -> int:
        return sum(p.numel() for p in self.core.parameters())

    def _side_info(self, cond_mask):
        B, K, L = cond_mask.shape
        tp = torch.arange(L, device=self.device, dtype=torch.float32).expand(B, L)
        return self.core.get_side_info(tp, cond_mask)

    # ------------------------------------------------------------------ training
    def fit(self, x_train: np.ndarray, x_val: np.ndarray, n_iters: int = 20000, batch_size: int = 64,
            lr: float = 1e-3, seed: int = 0, eval_every: int = 1000, log=print):
        """Train with Adam and keep the checkpoint with the lowest validation loss."""
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        xt = torch.tensor(x_train, dtype=torch.float32)
        opt = torch.optim.Adam(self.core.parameters(), lr=lr, weight_decay=1e-6)
        sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(0.75 * n_iters), int(0.9 * n_iters)], 0.1)
        val = self._fixed_val(x_val, seed=12345)
        best, best_state, t_start, run = np.inf, None, time.time(), []
        for it in range(1, n_iters + 1):
            self.core.train()
            idx = torch.randint(0, len(xt), (batch_size,), generator=g)
            x = xt[idx].to(self.device)
            cond = training_mask(x.shape, g, self.device)
            target = 1.0 - cond
            loss = self.core.backbone.calc_loss(x, cond, target, self._side_info(cond))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            run.append(loss.item())
            if it % eval_every == 0 or it == n_iters:
                vl = self.val_loss(val)
                rec = dict(iter=it, train_loss=float(np.mean(run)), val_loss=vl, sec=time.time() - t_start)
                self.history.append(rec)
                run = []
                if vl < best:
                    best, best_state = vl, copy.deepcopy(self.core.state_dict())
                log(f"  it {it:6d}  train {rec['train_loss']:.4f}  val {vl:.4f}  ({rec['sec']:.0f}s)")
        self.core.load_state_dict(best_state)
        return self

    def _fixed_val(self, x_val, seed):
        g = torch.Generator().manual_seed(seed)
        x = torch.tensor(x_val, dtype=torch.float32)
        cond = training_mask(x.shape, g)
        t = torch.randint(0, self.cfg.n_diffusion_steps, (len(x),), generator=g)
        noise = torch.randn(x.shape, generator=g)
        return x, cond, t, noise

    @torch.no_grad()
    def val_loss(self, val, batch_size=256) -> float:
        """Denoising loss on a fixed validation set of masks, steps and noise."""
        self.core.eval()
        x, cond, t, noise = val
        ab = torch.tensor(self.alpha_bar, dtype=torch.float32)
        tot, cnt = 0.0, 0.0
        for s in range(0, len(x), batch_size):
            xb, cb, tb, nb = (a[s:s + batch_size].to(self.device) for a in (x, cond, t, noise))
            a = ab[tb.cpu()].to(self.device)[:, None, None]
            noisy = a.sqrt() * xb + (1 - a).sqrt() * nb
            inp = self.core.backbone.set_input_to_diffmodel(noisy, xb, cb)
            pred = self.core.backbone.diff_model(inp, self._side_info(cb), tb)
            tm = 1 - cb
            tot += (((nb - pred) * tm) ** 2).sum().item()
            cnt += tm.sum().item()
        return tot / cnt

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(self, x_obs: np.ndarray, cond_mask: np.ndarray, n_samples: int = 32, steps: int | None = None,
               ddim: bool = False, seed: int = 0, max_batch: int = 4096) -> np.ndarray:
        """Posterior samples (n, S, K, T); observed entries are copied from x_obs."""
        self.core.eval()
        n, K, L = x_obs.shape
        S = n_samples
        x_obs = np.where(cond_mask > 0, x_obs, 0.0)
        Tn = self.cfg.n_diffusion_steps
        ts = list(range(Tn)) if steps is None else sorted(set(np.linspace(0, Tn - 1, steps).round().astype(int)))
        out = np.empty((n, S, K, L), dtype=np.float32)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        if self.device.type == "cuda":
            max_batch = min(max_batch, 65535 // max(K, L))
        per = max(1, max_batch // S)
        for s0 in range(0, n, per):
            xo = torch.tensor(x_obs[s0:s0 + per], dtype=torch.float32)
            cm = torch.tensor(cond_mask[s0:s0 + per], dtype=torch.float32)
            b = len(xo)
            xo = xo.repeat_interleave(S, 0).to(self.device)
            cm = cm.repeat_interleave(S, 0).to(self.device)
            side = self._side_info(cm)
            cur = torch.randn(xo.shape, generator=gen).to(self.device)
            for j in range(len(ts) - 1, -1, -1):
                t = ts[j]
                ab = self.alpha_bar[t]
                ab_prev = self.alpha_bar[ts[j - 1]] if j > 0 else 1.0
                inp = torch.cat([(cm * xo).unsqueeze(1), ((1 - cm) * cur).unsqueeze(1)], dim=1)
                eps = self.core.backbone.diff_model(inp, side, torch.tensor([t], device=self.device))
                if ddim:
                    x0 = (cur - np.sqrt(1 - ab) * eps) / np.sqrt(ab)
                    cur = np.sqrt(ab_prev) * x0 + np.sqrt(1 - ab_prev) * eps
                else:
                    beta = 1 - ab / ab_prev
                    cur = (cur - beta / np.sqrt(1 - ab) * eps) / np.sqrt(1 - beta)
                    if j > 0:
                        sig = np.sqrt((1 - ab_prev) / (1 - ab) * beta)
                        cur = cur + sig * torch.randn(cur.shape, generator=gen).to(self.device)
            res = (cm * xo + (1 - cm) * cur).reshape(b, S, K, L)
            out[s0:s0 + b] = res.cpu().numpy()
        return out

    # ------------------------------------------------------------------ io
    def save(self, path: str | Path, extra: dict | None = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.core.state_dict(), path)
        meta = dict(config=asdict(self.cfg), history=self.history, n_params=self.n_params(), **(extra or {}))
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=float))

    @classmethod
    def load(cls, path: str | Path, device=None) -> "CSDI":
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        m = cls(CSDIConfig(**meta["config"]), device)
        m.core.load_state_dict(torch.load(path, map_location=m.device, weights_only=True))
        m.history = meta.get("history", [])
        m.meta = meta
        return m
