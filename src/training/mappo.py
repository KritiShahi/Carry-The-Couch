"""MAPPO update: clipped surrogate, clipped value loss, entropy bonus, grad clipping, KL early stop."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict

import torch
import torch.nn as nn


@dataclass
class PPOConfig:
    lr: float = 3e-4
    adam_eps: float = 1e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_clip_eps: float = 0.2      # set <= 0 to disable value clipping
    vf_coef: float = 0.5
    ent_coef_start: float = 0.01
    ent_coef_end: float = 0.001
    max_grad_norm: float = 0.5
    epochs: int = 5
    num_minibatches: int = 4
    target_kl: float = 0.02          # set <= 0 to disable early stopping
    anneal_lr: bool = True

    def to_dict(self):
        return asdict(self)


class MAPPO:
    def __init__(self, policy: nn.Module, cfg: PPOConfig):
        self.policy = policy
        self.cfg = cfg
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=cfg.adam_eps)

    def set_progress(self, frac_remaining: float) -> float:
        """Linear LR decay + entropy-coef decay. frac_remaining in [0, 1]. Returns entropy coef."""
        frac_remaining = float(min(max(frac_remaining, 0.0), 1.0))
        if self.cfg.anneal_lr:
            for g in self.optimizer.param_groups:
                g["lr"] = self.cfg.lr * max(frac_remaining, 0.05)
        return self.cfg.ent_coef_end + (self.cfg.ent_coef_start - self.cfg.ent_coef_end) * frac_remaining

    def update(self, data: Dict[str, torch.Tensor], ent_coef: float, epochs: int = None) -> Dict[str, float]:
        cfg = self.cfg
        epochs = epochs or cfg.epochs
        M = data["obs_flat"].shape[0]
        mb_size = max(M // cfg.num_minibatches, 1)
        input_keys = [k for k in ("obs_flat", "peer_feats", "peer_mask", "global_flat", "agent_set", "agent_mask") if k in data]

        # Value normalization (MAPPO paper, Sec 5.1): update the running return statistics once per update, then train
        # the critic on normalized targets. Stored values are in return units, so normalize them the same way.
        returns_t, values_t = data["returns"], data["values"]
        if getattr(self.policy, "value_norm", False):
            self.policy.ret_rms.update(returns_t.unsqueeze(-1))
            with torch.no_grad():
                returns_t = self.policy.normalize_value(returns_t)
                values_t = self.policy.normalize_value(values_t)

        stats = {k: 0.0 for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac")}
        n_updates = 0
        early_stop = False
        for _ in range(epochs):
            perm = torch.randperm(M, device=data["obs_flat"].device)
            for start in range(0, M, mb_size):
                idx = perm[start:start + mb_size]
                mb = {k: data[k][idx] for k in input_keys}
                new_logp, entropy, new_v = self.policy.evaluate_actions(mb, data["actions"][idx])

                logratio = new_logp - data["logp"][idx]
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean()
                    clip_frac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean()

                adv = data["advantages"][idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)       # per-minibatch normalization
                pg_loss = torch.max(-adv * ratio, -adv * ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps)).mean()

                ret, old_v = returns_t[idx], values_t[idx]
                if cfg.value_clip_eps > 0:
                    v_clipped = old_v + (new_v - old_v).clamp(-cfg.value_clip_eps, cfg.value_clip_eps)
                    v_loss = 0.5 * torch.max((new_v - ret) ** 2, (v_clipped - ret) ** 2).mean()
                else:
                    v_loss = 0.5 * ((new_v - ret) ** 2).mean()

                ent = entropy.mean()
                loss = pg_loss - ent_coef * ent + cfg.vf_coef * v_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                stats["policy_loss"] += pg_loss.item()
                stats["value_loss"] += v_loss.item()
                stats["entropy"] += ent.item()
                stats["approx_kl"] += approx_kl.item()
                stats["clip_frac"] += clip_frac.item()
                n_updates += 1
                if cfg.target_kl > 0 and approx_kl.item() > 1.5 * cfg.target_kl:
                    early_stop = True
                    break
            if early_stop:
                break

        out = {k: v / max(n_updates, 1) for k, v in stats.items()}
        y, v = data["returns"], data["values"]
        var_y = y.var()
        out["explained_variance"] = float("nan") if var_y == 0 else (1 - (y - v).var() / var_y).item()
        out["n_minibatch_updates"] = n_updates
        out["early_stop"] = float(early_stop)
        out["lr"] = self.optimizer.param_groups[0]["lr"]
        return out
