"""Deterministic evaluation of policies and baselines on fixed validation seeds.

Seed convention (Milestone 2 Sec. 5.3):
  train      : 0 - 9,999      (env seed = run_seed * 1000 + group index)
  validation : 10,000 + 100 * level + N   (one batched env of `num_envs` episodes)
  hidden test: 20,000+        (never used in Milestone 2)
"""
from __future__ import annotations

import random
from contextlib import contextmanager
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from ..baselines.heuristic_baseline import DecentralizedPotentialFieldPolicy
from ..baselines.scripted_controller import ScriptedPrivilegedController
from ..env.wrappers import make_couch_env
from .state import build_step_batch, flatten_agents

VAL_SEED_BASE = 10_000
HIDDEN_SEED_BASE = 20_000


def val_seed(level: int, n_agents: int) -> int:
    return VAL_SEED_BASE + 100 * level + n_agents


@contextmanager
def preserve_global_rng():
    """Eval must not perturb the training RNG streams (VMAS seeding touches global RNGs)."""
    t, n, r = torch.get_rng_state(), np.random.get_state(), random.getstate()
    try:
        yield
    finally:
        torch.set_rng_state(t)
        np.random.set_state(n)
        random.setstate(r)


# ------------------------------------------------------------------ act functions
def policy_act_fn(policy, deterministic: bool = True) -> Callable:
    with_global = getattr(policy, "critic_type", "ippo") == "mappo"

    def act(obs, env):
        batch = build_step_batch(obs, env.scenario, with_global=False)
        B, N = batch["obs_flat"].shape[:2]
        a, _, _ = _actor_only(policy, flatten_agents(batch), deterministic)
        a = a.clamp(-1, 1).view(B, N, 2)
        return [a[:, i] for i in range(N)]

    # Env settings the policy was trained with that change its inputs (v15 lidar); rollouts pass them to the env.
    act.env_kwargs = dict(policy.config.get("sensing", {})) if hasattr(policy, "config") else {}
    return act


@torch.no_grad()
def _actor_only(policy, flat, deterministic):
    dist = policy.distribution(flat)
    a = dist.mean if deterministic else dist.sample()
    return a, None, None


def heuristic_act_fn() -> Callable:
    """NOTE: the heuristic uses agent_idx to assign contact slots (an identity input)."""
    pol = DecentralizedPotentialFieldPolicy()

    def act(obs, env):
        return pol.act_team([o["flat24"] for o in obs])

    return act


def random_act_fn() -> Callable:
    def act(obs, env):
        return [torch.rand(env.num_envs, 2, device=env.device) * 2 - 1 for _ in obs]

    return act


def scripted_act_fn(**kwargs) -> Callable:
    ctrl = ScriptedPrivilegedController(**kwargs)

    def act(obs, env):
        return ctrl.act(env)

    act.reset = ctrl.reset
    return act


# ------------------------------------------------------------------ episode runner
@torch.no_grad()
def run_episodes(
    act_fn: Callable,
    level: int,
    n_agents: int,
    num_envs: int = 50,
    seed: Optional[int] = None,
    max_steps: int = 500,
    pos_tol: float = 0.2,
    rot_tol: float = 0.15,
    noise_sigma: float = 0.05,
    layout=None,
    body_design=None,
    deadlock_window: int = 100,
    deadlock_disp: float = 0.05,
    couch_mass: Optional[float] = None,   # None = LayoutConfig default (40 kg); must match training
    shape_aware_spawn: bool = False,      # must match training (start-state distribution)
    safe_spawn: bool = False,             # move overlapping starts to free slots (valid starts unchanged)
    fix_goal_distance: bool = False,      # L1: never start the couch next to the goal
    env_extra: Optional[Dict] = None,     # other scenario kwargs (e.g. corridor_inset, lidar settings)
) -> Dict[str, float]:
    """Runs exactly one episode per parallel env and returns aggregate metrics."""
    seed = val_seed(level, n_agents) if seed is None else seed
    with preserve_global_rng():
        env = make_couch_env(
            num_envs=num_envs, n_agents=n_agents, layout_level=None if layout is not None else level,
            layout=layout, seed=seed, noise_sigma=noise_sigma, max_steps=max_steps,
            body_design=body_design, obs_mode="structured",
            success_pos_tol=pos_tol, success_rot_tol=rot_tol, couch_mass=couch_mass,
            shape_aware_spawn=shape_aware_spawn, safe_spawn=safe_spawn, fix_goal_distance=fix_goal_distance,
            **{**getattr(act_fn, "env_kwargs", {}), **(env_extra or {})},
        )
        if hasattr(act_fn, "reset"):
            act_fn.reset()
        obs = env.reset()
        sc = env.scenario
        dev = env.device
        max_steps = int(sc.max_steps)   # may be raised per layout (env_extra max_steps_by_level)
        B = num_envs
        init_dist = torch.linalg.vector_norm(sc.couch.state.pos - sc.goal.state.pos, dim=-1)
        finished = torch.zeros(B, dtype=torch.bool, device=dev)
        success = torch.zeros(B, dtype=torch.bool, device=dev)
        steps_to_goal = torch.full((B,), float(max_steps), device=dev)
        final_dist = init_dist.clone()
        final_rot = torch.zeros(B, device=dev)
        wall = torch.zeros(B, dtype=torch.bool, device=dev)
        deadlock = torch.zeros(B, dtype=torch.bool, device=dev)
        history: List[torch.Tensor] = []

        for t in range(max_steps):
            obs, _, dones, infos = env.step(act_fn(obs, env))
            info = infos[0]
            live = ~finished
            wall |= info["couch_wall_contact"] & live
            pos = sc.couch.state.pos.clone()
            history.append(pos)
            if len(history) > deadlock_window:
                history.pop(0)
                disp = torch.linalg.vector_norm(pos - history[0], dim=-1)
                deadlock |= (disp < deadlock_disp) & live & ~info["success"]
            new_done = dones & live
            success |= info["success"] & live
            steps_to_goal = torch.where(info["success"] & live, torch.full_like(steps_to_goal, t + 1), steps_to_goal)
            final_dist = torch.where(new_done, info["dist_to_goal"], final_dist)
            final_rot = torch.where(new_done, info["rot_err_to_goal"], final_rot)
            finished |= dones
            if finished.all():
                break
        # envs that never reported done (should not happen) keep their last state
        final_dist = torch.where(finished, final_dist, info["dist_to_goal"])
        final_rot = torch.where(finished, final_rot, info["rot_err_to_goal"])

    dt = sc.world.dt
    out = {
        "level": level, "n_agents": n_agents, "num_episodes": B, "seed": seed,
        "success_rate": success.float().mean().item(),
        "mean_time_to_goal_s": (steps_to_goal[success].mean().item() * dt) if success.any() else float("nan"),
        "mean_initial_dist": init_dist.mean().item(),
        "mean_final_dist": final_dist.mean().item(),
        "mean_final_rot_err": final_rot.mean().item(),
        "mean_progress": (init_dist - final_dist).mean().item(),
        "wall_contact_rate": wall.float().mean().item(),
        "deadlock_rate": deadlock.float().mean().item(),
        "pos_tol": pos_tol, "rot_tol": rot_tol, "max_steps": max_steps, "noise_sigma": noise_sigma,
    }
    return out
