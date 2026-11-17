"""Decentralized Closed-Loop Heuristic Baseline Controller for Carry the Couch Together.

Implements an artificial potential-field controller operating directly on local 24D
ego-centric observations. Agents autonomously coordinate contact allocation,
circumnavigation to the rear face, and forward push forces toward the target goal pose.
"""
from typing import Dict, List, Optional, Tuple, Any
import math
import torch
from vmas.simulator.environment.environment import Environment


class DecentralizedPotentialFieldPolicy:
    """Decentralized potential-field policy operating directly on 24D local observations.
    
    Observation Layout (24D):
      - [0:6]   Ego-Dynamics: [v_ego_x, v_ego_y, omega, prev_act_x, prev_act_y, speed]
      - [6:14]  Relative Couch Perception: [delta_p_couch_ego (2D), sin_tc, cos_tc, delta_v_couch (2D), contact_normal (2D)]
      - [14:18] Relative Goal Guidance: [delta_p_goal_ego (2D), sin_tg, cos_tg]
      - [18:22] Permutation-Invariant Peer Features: [rel_p_peer_sum (2D), rel_v_peer_sum (2D)]
      - [22:24] Private Stochastic Noise: [xi_x, xi_y]
    """

    def __init__(
        self,
        k_push: float = 1.0,
        k_rot: float = 0.3,
        rear_standoff: float = 0.55,
        lateral_span: float = 0.25,
        noise_gain: float = 0.1,
    ):
        self.k_push = k_push
        self.k_rot = k_rot
        self.rear_standoff = rear_standoff
        self.lateral_span = lateral_span
        self.noise_gain = noise_gain

    def act(
        self,
        obs: torch.Tensor,
        agent_idx: int = 0,
        num_agents: int = 2
    ) -> torch.Tensor:
        """Computes continuous 2D planar action [fx, fy] in [-1, 1] for an agent across batch_dim.
        
        Args:
            obs: Observation tensor of shape (batch_dim, 24).
            agent_idx: Index of agent in the team (0 <= agent_idx < num_agents).
            num_agents: Total team size N.
            
        Returns:
            action: Continuous planar force tensor of shape (batch_dim, 2) in [-1, 1].
        """
        batch_dim = obs.shape[0]
        device = obs.device

        # 1. Parse local observation features
        delta_p_couch = obs[:, 6:8]
        dist_couch = torch.linalg.vector_norm(delta_p_couch, dim=-1, keepdim=True).clamp(min=1e-4)

        delta_p_goal = obs[:, 14:16]
        sin_tc = obs[:, 8:9]
        cos_tc = obs[:, 9:10]
        sin_tg = obs[:, 16:17]
        cos_tg = obs[:, 17:18]

        contact_norm = obs[:, 12:14]
        is_contact = (torch.linalg.vector_norm(contact_norm, dim=-1, keepdim=True) > 1e-4)

        # 2. Vector from couch to goal in agent body frame
        c2g = delta_p_goal - delta_p_couch
        c2g_dist = torch.linalg.vector_norm(c2g, dim=-1, keepdim=True).clamp(min=1e-4)
        c2g_dir = c2g / c2g_dist
        c2g_perp = torch.cat([-c2g_dir[:, 1:2], c2g_dir[:, 0:1]], dim=-1)

        # Relative orientation error between couch and target heading: sin(tg - tc)
        sin_rot_err = sin_tg * cos_tc - cos_tg * sin_tc

        # 3. Lateral slot allocation along rear face
        if num_agents > 1:
            lat_fraction = (agent_idx - (num_agents - 1) / 2.0) / ((num_agents - 1) / 2.0)
            lat_offset = lat_fraction * self.lateral_span
        else:
            lat_offset = 0.0

        target_from_couch = -self.rear_standoff * c2g_dir + (lat_offset * c2g_perp)
        to_target = delta_p_couch + target_from_couch
        dist_to_target = torch.linalg.vector_norm(to_target, dim=-1, keepdim=True).clamp(min=1e-4)

        # 4. Phase classification: Behind couch vs. in front/circumnavigation
        couch_to_agent = -delta_p_couch
        proj_goal = torch.sum(couch_to_agent * c2g_dir, dim=-1, keepdim=True)
        is_behind = (proj_goal < -0.30)

        # 5. Force computation
        # A. Pushing mode: forward thrust along goal direction + slight normal force into couch
        couch_dir = delta_p_couch / dist_couch
        differential_torque = c2g_perp * (lat_offset * sin_rot_err * self.k_rot)
        push_force = c2g_dir * self.k_push + couch_dir * 0.40 + differential_torque
        push_act = push_force / torch.linalg.vector_norm(push_force, dim=-1, keepdim=True).clamp(min=1e-4)

        # B. Navigation / Circumnavigation mode: steer toward rear slot, avoiding front impact
        in_front = (dist_couch < 0.70) & (proj_goal > -0.20)
        circumnav_sign = 1.0 if lat_offset >= 0 else -1.0
        circumnav_force = c2g_perp * circumnav_sign * 1.0 - c2g_dir * 0.60
        circumnav_act = circumnav_force / torch.linalg.vector_norm(circumnav_force, dim=-1, keepdim=True).clamp(min=1e-4)

        nav_act = to_target / dist_to_target
        nav_act = torch.where(in_front, circumnav_act, nav_act)

        # Combine pushing and navigation
        action = torch.where(is_behind, push_act, nav_act)

        # Add private stochastic noise channel for symmetry breaking
        noise = obs[:, 22:24] * self.noise_gain
        action = action + noise

        return torch.clamp(action, -1.0, 1.0)

    def act_team(self, observations: List[torch.Tensor]) -> List[torch.Tensor]:
        """Generates actions for the entire team from a list of agent observations."""
        num_agents = len(observations)
        return [self.act(obs, agent_idx=i, num_agents=num_agents) for i, obs in enumerate(observations)]


class HeuristicBaselineController:
    """Evaluation harness and wrapper for the heuristic potential-field baseline."""

    def __init__(self, policy: Optional[DecentralizedPotentialFieldPolicy] = None):
        self.policy = policy or DecentralizedPotentialFieldPolicy()

    def evaluate(
        self,
        env: Environment,
        max_steps: int = 500
    ) -> Dict[str, Any]:
        """Runs a complete evaluation across the vectorized environment batch.
        
        Args:
            env: Vectorized VMAS environment.
            max_steps: Maximum step horizon per episode.
            
        Returns:
            Dictionary containing benchmark metrics:
              - 'success_rate': Fraction of parallel envs that reached the goal.
              - 'mean_initial_dist': Mean starting distance from couch to goal (m).
              - 'mean_final_dist': Mean final distance from couch to goal (m).
              - 'mean_progress': Mean distance closed toward goal (m).
              - 'mean_steps_to_goal': Mean steps taken by successful environments.
              - 'wall_contact_rate': Fraction of envs with couch-wall collision.
        """
        obs = env.reset()
        batch_dim = env.num_envs
        device = env.device

        init_dist = torch.linalg.vector_norm(
            env.scenario.couch.state.pos - env.scenario.goal.state.pos, dim=-1
        ).clone()

        min_dist = init_dist.clone()
        success_step = torch.full((batch_dim,), -1, dtype=torch.long, device=device)
        couch_hit_wall = torch.zeros(batch_dim, dtype=torch.bool, device=device)

        for step in range(max_steps):
            actions = self.policy.act_team(obs)
            obs, rewards, dones, infos = env.step(actions)

            current_dist = torch.linalg.vector_norm(
                env.scenario.couch.state.pos - env.scenario.goal.state.pos, dim=-1
            )
            min_dist = torch.minimum(min_dist, current_dist)

            # Record success timing
            is_success = infos[0].get("success", torch.zeros(batch_dim, dtype=torch.bool, device=device))
            new_success = is_success & (success_step < 0)
            success_step[new_success] = step

            # Record wall contacts
            if "couch_wall_contact" in infos[0]:
                couch_hit_wall |= infos[0]["couch_wall_contact"]

            if dones.all():
                break

        final_dist = torch.linalg.vector_norm(
            env.scenario.couch.state.pos - env.scenario.goal.state.pos, dim=-1
        )
        progress = init_dist - final_dist
        solved_mask = success_step >= 0
        success_rate = solved_mask.float().mean().item()

        metrics = {
            "num_envs": batch_dim,
            "success_rate": success_rate,
            "mean_initial_dist": init_dist.mean().item(),
            "mean_final_dist": final_dist.mean().item(),
            "mean_min_dist": min_dist.mean().item(),
            "mean_progress": progress.mean().item(),
            "wall_contact_rate": couch_hit_wall.float().mean().item(),
        }

        if solved_mask.any():
            metrics["mean_steps_to_goal"] = success_step[solved_mask].float().mean().item()
        else:
            metrics["mean_steps_to_goal"] = float(max_steps)

        return metrics
