"""Permutation-invariant shared Actor-Critic for Carry the Couch Together (Milestone 2).

One set of weights controls every creature. There is no agent ID anywhere in the inputs:
  * the actor sees only the agent's local 20D observation + an unordered set of visible peers;
  * the critic is either local (IPPO) or a permutation-invariant team-level critic (MAPPO).

Shapes (M = any flattened batch of agent-samples, K = max peers, N = max agents):
  obs_flat   (M, 20)       ego 6 + couch 8 + goal 4 + private noise 2
  peer_feats (M, K, 4)     per-teammate [rel_pos_ego (2), rel_vel_ego (2)], zero padded
  peer_mask  (M, K) bool   True for visible teammates
  global_flat(M, G)        team-level state (MAPPO critic only)
  agent_set  (M, N, A)     every agent's state relative to the couch (MAPPO critic only)
  agent_mask (M, N) bool
"""
from __future__ import annotations

import hashlib
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.distributions import Normal

OBS_FLAT_DIM = 20
PEER_FEAT_DIM = 4
ACTION_DIM = 2


# ---------------------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------------------
def layer_init(layer: nn.Linear, gain: float = math.sqrt(2), bias: float = 0.0) -> nn.Linear:
    """Orthogonal init (PPO implementation detail #2)."""
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, bias)
    return layer


def mlp(in_dim: int, hidden: int, out_dim: int, layernorm: bool = False) -> nn.Sequential:
    layers = [layer_init(nn.Linear(in_dim, hidden))]
    if layernorm:
        layers.append(nn.LayerNorm(hidden))
    layers += [nn.Tanh(), layer_init(nn.Linear(hidden, out_dim))]
    if layernorm:
        layers.append(nn.LayerNorm(out_dim))
    layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class RunningMeanStd(nn.Module):
    """Running mean/variance (parallel Welford). Stored as buffers so it is saved in checkpoints."""

    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-4, clip: float = 10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("var", torch.ones(shape))
        self.register_buffer("count", torch.tensor(epsilon))
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, *self.mean.shape)
        if x.shape[0] == 0:
            return
        batch_mean = x.mean(0)
        batch_var = x.var(0, unbiased=False)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot
        m2 = self.var * self.count + batch_var * batch_count + delta.pow(2) * self.count * batch_count / tot
        self.mean.copy_(new_mean)
        self.var.copy_(m2 / tot)
        self.count.copy_(tot)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -self.clip, self.clip)


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mean over dim 1 using a bool mask. Returns (mean, any_visible_flag)."""
    m = mask.unsqueeze(-1).to(x.dtype)
    count = m.sum(1)
    mean = (x * m).sum(1) / count.clamp(min=1.0)
    return mean, (count > 0).to(x.dtype)


# ---------------------------------------------------------------------------------------
# Set encoders
# ---------------------------------------------------------------------------------------
class DeepSetEncoder(nn.Module):
    """h = rho( mean_{j visible} phi(f_j) ).

    Mean (not sum) pooling keeps the embedding scale independent of team size, which is
    what zero-shot transfer from N<=4 to N=8..12 needs. A binary "any peer visible" flag is
    appended instead of a raw count (a count would be out-of-distribution at larger N).
    """

    def __init__(self, in_dim: int, phi_dim: int = 64, out_dim: int = 32):
        super().__init__()
        self.phi = nn.Sequential(
            layer_init(nn.Linear(in_dim, phi_dim)), nn.Tanh(),
            layer_init(nn.Linear(phi_dim, phi_dim)), nn.Tanh(),
        )
        self.rho = nn.Sequential(layer_init(nn.Linear(phi_dim + 1, out_dim)), nn.Tanh())
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 0:  # no peers at all
            pooled = torch.zeros(x.shape[0], self.phi[-2].out_features, device=x.device)
            flag = torch.zeros(x.shape[0], 1, device=x.device)
        else:
            pooled, flag = masked_mean(self.phi(x), mask)
        return self.rho(torch.cat([pooled, flag], dim=-1))


# ---------------------------------------------------------------------------------------
# Actor-Critic
# ---------------------------------------------------------------------------------------
class SharedActorCritic(nn.Module):
    def __init__(
        self,
        critic_type: str = "mappo",   # "mappo" (team-level critic) or "ippo" (local critic)
        global_dim: int = 0,
        agent_state_dim: int = 0,
        hidden: int = 128,
        phi_dim: int = 64,
        peer_embed_dim: int = 32,
        init_log_std: float = -0.5,
        normalize_obs: bool = True,
        min_log_std: float = -5.0,   # exploration floor: std never drops below exp(min_log_std)
        value_norm: bool = False,    # MAPPO paper Sec 5.1: critic predicts normalized returns
        obs_dim: int = OBS_FLAT_DIM, # local observation width (20, or 20 + lidar rays in v15)
        sensing: Optional[Dict] = None,  # env settings the policy needs at evaluation (lidar), stored in the config
    ):
        super().__init__()
        if critic_type not in ("mappo", "ippo"):
            raise ValueError("critic_type must be 'mappo' or 'ippo'")
        if critic_type == "mappo" and (global_dim <= 0 or agent_state_dim <= 0):
            raise ValueError("MAPPO critic needs global_dim and agent_state_dim > 0")
        self.critic_type = critic_type
        self.normalize_obs = normalize_obs
        self.config = dict(
            critic_type=critic_type, global_dim=global_dim, agent_state_dim=agent_state_dim,
            hidden=hidden, phi_dim=phi_dim, peer_embed_dim=peer_embed_dim,
            init_log_std=init_log_std, normalize_obs=normalize_obs, min_log_std=min_log_std,
        )
        self.min_log_std = min_log_std
        # Value normalization (MAPPO paper, Sec 5.1). The key is added to config only when on, so checkpoints from
        # earlier runs (which have no such key) still load and warm-start unchanged.
        self.value_norm = value_norm
        if value_norm:
            self.config["value_norm"] = True
            self.ret_rms = RunningMeanStd((1,))
        # Same rule for v15 keys: only added when used, so v1-v14 checkpoints load unchanged.
        if obs_dim != OBS_FLAT_DIM:
            self.config["obs_dim"] = obs_dim
        if sensing:
            self.config["sensing"] = dict(sensing)
        self.obs_dim = obs_dim

        # Observation normalizers (updated only during rollout collection; frozen at eval)
        self.obs_rms = RunningMeanStd((obs_dim,))
        self.peer_rms = RunningMeanStd((PEER_FEAT_DIM,))

        # --- Actor ---
        self.actor_peers = DeepSetEncoder(PEER_FEAT_DIM, phi_dim, peer_embed_dim)
        self.actor_trunk = mlp(obs_dim + peer_embed_dim, hidden, hidden, layernorm=True)
        self.actor_mean = layer_init(nn.Linear(hidden, ACTION_DIM), gain=0.01)
        self.actor_log_std = nn.Parameter(torch.full((ACTION_DIM,), init_log_std))

        # --- Critic ---
        self.critic_peers = DeepSetEncoder(PEER_FEAT_DIM, phi_dim, peer_embed_dim)
        critic_in = obs_dim + peer_embed_dim
        if critic_type == "mappo":
            self.global_rms = RunningMeanStd((global_dim,))
            self.agent_rms = RunningMeanStd((agent_state_dim,))
            self.critic_team = DeepSetEncoder(agent_state_dim, phi_dim, peer_embed_dim)
            critic_in += global_dim + peer_embed_dim
        self.critic_trunk = mlp(critic_in, hidden, hidden, layernorm=True)
        self.critic_head = layer_init(nn.Linear(hidden, 1), gain=1.0)

    # ---------------- normalization ----------------
    @torch.no_grad()
    def update_normalizers(self, batch: Dict[str, torch.Tensor]) -> None:
        if not self.normalize_obs:
            return
        self.obs_rms.update(batch["obs_flat"])
        if batch["peer_feats"].shape[1] > 0:
            self.peer_rms.update(batch["peer_feats"][batch["peer_mask"]])
        if self.critic_type == "mappo":
            self.global_rms.update(batch["global_flat"])
            self.agent_rms.update(batch["agent_set"][batch["agent_mask"]])

    def _norm(self, rms: RunningMeanStd, x: torch.Tensor) -> torch.Tensor:
        return rms.normalize(x) if self.normalize_obs else x

    def _local_inputs(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._norm(self.obs_rms, batch["obs_flat"]), self._norm(self.peer_rms, batch["peer_feats"])

    # ---------------- actor ----------------
    def distribution(self, batch: Dict[str, torch.Tensor]) -> Normal:
        obs, peers = self._local_inputs(batch)
        h_peers = self.actor_peers(peers, batch["peer_mask"])
        h = self.actor_trunk(torch.cat([obs, h_peers], dim=-1))
        mean = self.actor_mean(h)
        std = self.action_std().expand_as(mean)
        return Normal(mean, std)

    def action_std(self) -> torch.Tensor:
        """Effective exploration std after the floor/ceiling clamp (what is actually sampled with)."""
        return self.actor_log_std.clamp(self.min_log_std, 2.0).exp()

    # ---------------- critic ----------------
    def value(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Value in return units (de-normalized when value_norm is on); used for GAE and bootstrapping."""
        v = self.value_raw(batch)
        return self.denormalize_value(v) if self.value_norm else v

    def normalize_value(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.ret_rms.mean) / torch.sqrt(self.ret_rms.var + 1e-8)

    def denormalize_value(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sqrt(self.ret_rms.var + 1e-8) + self.ret_rms.mean

    def value_raw(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Critic head output (normalized units when value_norm is on)."""
        obs, peers = self._local_inputs(batch)
        parts = [obs, self.critic_peers(peers, batch["peer_mask"])]
        if self.critic_type == "mappo":
            parts.append(self._norm(self.global_rms, batch["global_flat"]))
            parts.append(self.critic_team(self._norm(self.agent_rms, batch["agent_set"]), batch["agent_mask"]))
        return self.critic_head(self.critic_trunk(torch.cat(parts, dim=-1))).squeeze(-1)

    # ---------------- API used by the trainer ----------------
    @torch.no_grad()
    def act(self, batch: Dict[str, torch.Tensor], deterministic: bool = False):
        """Returns (raw_action, log_prob, value). raw_action is UNclipped; clip only for the env."""
        dist = self.distribution(batch)
        action = dist.mean if deterministic else dist.sample()
        return action, dist.log_prob(action).sum(-1), self.value(batch)

    def evaluate_actions(self, batch: Dict[str, torch.Tensor], actions: torch.Tensor):
        dist = self.distribution(batch)
        # Raw critic output: normalized units when value_norm is on (MAPPO.update normalizes its targets to match)
        return dist.log_prob(actions).sum(-1), dist.entropy().sum(-1), self.value_raw(batch)

    def actor_parameters_sha256(self) -> str:
        """Hash of all policy (actor) weights; identical for every creature by construction."""
        h = hashlib.sha256()
        for name, p in sorted(self.state_dict().items()):
            if name.startswith(("actor", "obs_rms", "peer_rms")):
                h.update(name.encode())
                h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
