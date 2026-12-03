"""Batch builders: stack per-agent observations and build the team-level critic state.

Nothing here leaks agent identity into the *actor*. The MAPPO critic receives a
permutation-invariant set of all agent states (training-time only, CTDE).
"""
from __future__ import annotations

import math
from typing import Dict, List

import torch

NUM_LEVELS = 5
GLOBAL_DIM = 2 + 2 + 2 + 1 + 2 + 2 + 2 + 2 + 1 + NUM_LEVELS  # = 21
AGENT_STATE_DIM = 7


def stack_obs(obs_list: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """List over agents of dict obs (B, ...) -> dict of (B, N, ...)."""
    return {
        "obs_flat": torch.stack([o["obs_flat"] for o in obs_list], dim=1),
        "peer_feats": torch.stack([o["peer_feats"] for o in obs_list], dim=1),
        "peer_mask": torch.stack([o["peer_mask"] for o in obs_list], dim=1),
    }


def global_state(scenario) -> Dict[str, torch.Tensor]:
    """Team-level state for the MAPPO critic.

    global_flat (B, 21): couch pos, sin/cos rot, vel, ang vel, goal pos, sin/cos goal rot,
                         goal - couch, sin/cos heading error, episode time fraction, level one-hot
    agent_set   (B, N, 7): per agent [pos - couch (2), vel (2), sin/cos rot (2), in_contact (1)]
    """
    couch, goal = scenario.couch, scenario.goal
    b = couch.state.pos.shape[0]
    dev = couch.state.pos.device
    rot_c = couch.state.rot.squeeze(-1)
    rot_g = scenario.target_rot.squeeze(-1)
    err = rot_g - rot_c
    t_frac = (scenario.step_count.float() / float(scenario.max_steps)).unsqueeze(-1)
    level = int(getattr(scenario.layout.config, "level", 1))
    onehot = torch.zeros(b, NUM_LEVELS, device=dev)
    onehot[:, min(max(level, 1), NUM_LEVELS) - 1] = 1.0
    global_flat = torch.cat(
        [
            couch.state.pos,
            torch.stack([rot_c.sin(), rot_c.cos()], -1),
            couch.state.vel,
            couch.state.ang_vel,
            goal.state.pos,
            torch.stack([rot_g.sin(), rot_g.cos()], -1),
            goal.state.pos - couch.state.pos,
            torch.stack([err.sin(), err.cos()], -1),
            t_frac,
            onehot,
        ]
        # v15: critic-only couch lidar (walls / arena edge around the couch); absent when couch_lidar_rays == 0
        + ([scenario.couch_lidar()] if getattr(scenario, "couch_lidar_rays", 0) > 0 else []),
        dim=-1,
    )
    agents = []
    for a in scenario.world.agents:
        ra = a.state.rot.squeeze(-1)
        contact = scenario.world.is_overlapping(a, couch).float().unsqueeze(-1)
        agents.append(
            torch.cat(
                [a.state.pos - couch.state.pos, a.state.vel, torch.stack([ra.sin(), ra.cos()], -1), contact],
                dim=-1,
            )
        )
    return {"global_flat": global_flat, "agent_set": torch.stack(agents, dim=1)}


def build_step_batch(obs_list, scenario, with_global: bool = True) -> Dict[str, torch.Tensor]:
    """Per-step tensors shaped (B, N, ...). Critic inputs are broadcast to every agent."""
    batch = stack_obs(obs_list)
    if with_global:
        g = global_state(scenario)
        b, n = batch["obs_flat"].shape[:2]
        batch["global_flat"] = g["global_flat"].unsqueeze(1).expand(b, n, g["global_flat"].shape[-1])
        batch["agent_set"] = g["agent_set"].unsqueeze(1).expand(b, n, n, AGENT_STATE_DIM)
        batch["agent_mask"] = torch.ones(b, n, n, dtype=torch.bool, device=batch["obs_flat"].device)
    return batch


def flatten_agents(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """(B, N, ...) -> (B*N, ...) for the network."""
    # explicit B*N (not -1): with one agent the teammate tensors have zero size and -1 would be ambiguous
    return {k: v.reshape(v.shape[0] * v.shape[1], *v.shape[2:]) for k, v in batch.items()}


def pad_dim(x: torch.Tensor, dim: int, size: int, value=0) -> torch.Tensor:
    """Zero/False-pads tensor x along `dim` up to `size`."""
    cur = x.shape[dim]
    if cur >= size:
        return x
    pad_shape = list(x.shape)
    pad_shape[dim] = size - cur
    pad = torch.full(pad_shape, value, dtype=x.dtype, device=x.device)
    return torch.cat([x, pad], dim=dim)


def wrap_angle(x: torch.Tensor) -> torch.Tensor:
    return (x + math.pi) % (2 * math.pi) - math.pi
