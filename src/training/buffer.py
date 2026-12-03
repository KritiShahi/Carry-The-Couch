"""Vectorized multi-agent rollout buffer with GAE(gamma, lambda).

Terminated vs truncated are kept separate:
  * terminated (task success)  -> no bootstrap, V(s') = 0
  * truncated  (time limit)    -> bootstrap with V(s_final) computed BEFORE the env reset
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch

from .state import pad_dim


def compute_gae(
    rewards: torch.Tensor,           # (T, B, N)
    values: torch.Tensor,            # (T, B, N)
    terminated: torch.Tensor,        # (T, B) bool
    truncated: torch.Tensor,         # (T, B) bool
    bootstrap_values: torch.Tensor,  # (T, B, N)  V(s_final) where truncated, else ignored
    last_values: torch.Tensor,       # (B, N)     V(s_T) for the step after the rollout
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last_gae = torch.zeros_like(rewards[0])
    for t in reversed(range(T)):
        term = terminated[t].unsqueeze(-1).to(rewards.dtype)
        done = (terminated[t] | truncated[t]).unsqueeze(-1)
        next_v = last_values if t == T - 1 else values[t + 1]
        # After a done, values[t+1] belongs to a NEW episode, so use the stored final-state value.
        next_v = torch.where(done, bootstrap_values[t], next_v)
        delta = rewards[t] + gamma * next_v * (1.0 - term) - values[t]
        last_gae = delta + gamma * lam * (~done).to(rewards.dtype) * last_gae
        adv[t] = last_gae
    return adv, adv + values


class RolloutBuffer:
    """Stores one rollout for ONE env group (fixed team size N)."""

    def __init__(self, T: int, B: int, N: int, with_global: bool, device="cpu"):
        from .state import AGENT_STATE_DIM
        from ..models.shared_policy import PEER_FEAT_DIM, ACTION_DIM

        K = N - 1
        z = lambda *s, dtype=torch.float32: torch.zeros(*s, dtype=dtype, device=device)
        self.T, self.B, self.N, self.K = T, B, N, K
        self.with_global = with_global
        self.data: Dict[str, torch.Tensor] = {
            "peer_feats": z(T, B, N, K, PEER_FEAT_DIM),
            "peer_mask": z(T, B, N, K, dtype=torch.bool),
            "actions": z(T, B, N, ACTION_DIM),
            "logp": z(T, B, N),
            "values": z(T, B, N),
            "rewards": z(T, B, N),
            "bootstrap_values": z(T, B, N),
            "terminated": z(T, B, dtype=torch.bool),
            "truncated": z(T, B, dtype=torch.bool),
        }
        if with_global:
            self.data["agent_set"] = z(T, B, N, N, AGENT_STATE_DIM)
            self.data["agent_mask"] = z(T, B, N, N, dtype=torch.bool)
        self.advantages = None
        self.returns = None

    def insert(self, t: int, **kwargs: torch.Tensor) -> None:
        for k, v in kwargs.items():
            if k not in self.data:   # obs_flat / global_flat: width depends on the lidar settings, so allocate lazily
                self.data[k] = torch.zeros(self.T, *v.shape, dtype=v.dtype, device=v.device)
            self.data[k][t] = v

    def compute_returns(self, last_values: torch.Tensor, gamma: float, lam: float) -> None:
        d = self.data
        self.advantages, self.returns = compute_gae(
            d["rewards"], d["values"], d["terminated"], d["truncated"],
            d["bootstrap_values"], last_values, gamma, lam,
        )

    def flatten(self, k_pad: int, n_pad: int) -> Dict[str, torch.Tensor]:
        """Flatten (T, B, N) -> M samples, padding peer/agent sets so groups with different N concat."""
        d = self.data
        M = self.T * self.B * self.N
        out = {
            "obs_flat": d["obs_flat"].reshape(M, -1),
            "peer_feats": pad_dim(d["peer_feats"].reshape(M, self.K, -1), 1, k_pad),
            "peer_mask": pad_dim(d["peer_mask"].reshape(M, self.K), 1, k_pad, False),
            "actions": d["actions"].reshape(M, -1),
            "logp": d["logp"].reshape(M),
            "values": d["values"].reshape(M),
            "advantages": self.advantages.reshape(M),
            "returns": self.returns.reshape(M),
        }
        if self.with_global:
            out["global_flat"] = d["global_flat"].reshape(M, -1)
            out["agent_set"] = pad_dim(d["agent_set"].reshape(M, self.N, -1), 1, n_pad)
            out["agent_mask"] = pad_dim(d["agent_mask"].reshape(M, self.N), 1, n_pad, False)
        return out


def concat_batches(batches) -> Dict[str, torch.Tensor]:
    keys = batches[0].keys()
    return {k: torch.cat([b[k] for b in batches], dim=0) for k in keys}
