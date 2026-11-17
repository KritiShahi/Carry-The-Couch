"""Env groups and rollout collection (one VMAS env per (level, team size))."""
from __future__ import annotations

from typing import Dict, List, Optional

import torch

from ..body.design import BodyDesign
from ..env.wrappers import make_couch_env
from ..models.shared_policy import RunningMeanStd
from .buffer import RolloutBuffer
from .state import build_step_batch, flatten_agents

TRACKED_ACTIONS = ("translation", "arc_steering", "opposed_couple", "anchoring")


class RewardScaler:
    """Divides rewards by the running std of the discounted return (PPO detail: reward scaling)."""

    def __init__(self, gamma: float):
        self.gamma = gamma
        self.rms = RunningMeanStd(())

    def state_dict(self):
        return self.rms.state_dict()

    def load_state_dict(self, sd):
        self.rms.load_state_dict(sd)

    def scale(self, rewards: torch.Tensor, disc_ret: torch.Tensor, update: bool = True) -> torch.Tensor:
        if update:
            self.rms.update(disc_ret.reshape(-1))
        return rewards / torch.sqrt(self.rms.var + 1e-8)


class EnvGroup:
    """A vectorized env with fixed (level, N) plus its rollout state."""

    def __init__(
        self,
        level: int,
        n_agents: int,
        num_envs: int,
        seed: int,
        noise_sigma: float,
        max_steps: int,
        pos_tol: float,
        rot_tol: float,
        with_global: bool,
        body_design: Optional[BodyDesign] = None,
        layout=None,
        env_kwargs: Optional[Dict] = None,
    ):
        self.level, self.n_agents, self.num_envs = level, n_agents, num_envs
        self.with_global = with_global
        self.env = make_couch_env(
            num_envs=num_envs, n_agents=n_agents, layout_level=None if layout is not None else level,
            layout=layout, seed=seed, noise_sigma=noise_sigma, max_steps=max_steps,
            body_design=body_design, obs_mode="structured",
            success_pos_tol=pos_tol, success_rot_tol=rot_tol, **(env_kwargs or {}),
        )
        self.scenario = self.env.scenario
        self.obs = self.env.reset()
        dev = self.env.device
        self.ep_return = torch.zeros(num_envs, device=dev)
        self.ep_len = torch.zeros(num_envs, device=dev)
        self.ep_wall = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        self.disc_ret = torch.zeros(num_envs, n_agents, device=dev)

    def current_batch(self) -> Dict[str, torch.Tensor]:
        return build_step_batch(self.obs, self.scenario, self.with_global)

    @torch.no_grad()
    def collect(self, policy, T: int, scaler: Optional[RewardScaler], update_norm: bool = True):
        B, N = self.num_envs, self.n_agents
        buf = RolloutBuffer(T, B, N, self.with_global, device=self.env.device)
        episodes: List[Dict[str, float]] = []

        for t in range(T):
            batch = self.current_batch()
            flat = flatten_agents(batch)
            if update_norm:
                policy.update_normalizers(flat)
            action, logp, value = policy.act(flat)
            env_act = action.clamp(-1.0, 1.0).view(B, N, 2)

            next_obs, rews, dones, infos = self.env.step([env_act[:, i] for i in range(N)])
            raw_r = torch.stack(rews, dim=1)                       # (B, N)
            terminated = infos[0]["terminated"].clone()
            truncated = dones & ~terminated

            self.disc_ret = self.disc_ret * (scaler.gamma if scaler else 0.99) + raw_r
            r = scaler.scale(raw_r, self.disc_ret, update=update_norm) if scaler else raw_r

            boot = torch.zeros(B, N, device=self.env.device)
            if truncated.any():
                final = flatten_agents(build_step_batch(next_obs, self.scenario, self.with_global))
                boot = policy.value(final).view(B, N) * truncated.unsqueeze(-1)

            buf.insert(
                t,
                obs_flat=batch["obs_flat"], peer_feats=batch["peer_feats"], peer_mask=batch["peer_mask"],
                actions=action.view(B, N, 2), logp=logp.view(B, N), values=value.view(B, N),
                rewards=r, bootstrap_values=boot, terminated=terminated, truncated=truncated,
                **({k: batch[k] for k in ("global_flat", "agent_set", "agent_mask")} if self.with_global else {}),
            )

            self.ep_return += raw_r.mean(-1)
            self.ep_len += 1
            self.ep_wall |= infos[0]["couch_wall_contact"]

            if dones.any():
                idx = torch.nonzero(dones).flatten().tolist()
                for i in idx:
                    ep = {
                        "level": self.level, "n_agents": N,
                        "return": self.ep_return[i].item(), "length": self.ep_len[i].item(),
                        "success": float(terminated[i].item()), "wall_contact": float(self.ep_wall[i].item()),
                        "final_dist": infos[0]["dist_to_goal"][i].item(),
                    }
                    for a in TRACKED_ACTIONS:
                        ep[f"{a}_num_bouts"] = infos[0][f"{a}_num_bouts"][i].item()
                        ep[f"{a}_avg_bout_sec"] = infos[0][f"{a}_avg_bout_duration_sec"][i].item()
                    episodes.append(ep)
                    self.env.reset_at(i, return_observations=False)
                self.ep_return[dones] = 0
                self.ep_len[dones] = 0
                self.ep_wall[dones] = False
                self.disc_ret[dones] = 0
                next_obs = self.env.get_from_scenario(
                    get_observations=True, get_rewards=False, get_infos=False, get_dones=False
                )[0]
            self.obs = next_obs

        last_v = policy.value(flatten_agents(self.current_batch())).view(B, N)
        return buf, last_v, episodes
