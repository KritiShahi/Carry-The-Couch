#!/usr/bin/env python3
"""Compare trained MAPPO checkpoints with the baselines on exactly the same test episodes.

Same test as the v7/v9/v10 comparisons: L1, 2 agents, couch_mass 20, shape-aware spawn,
3 test seeds (777, 778, 779) x 300 episodes = 900 episodes per method, scored at
  - training tolerances: 0.3 m / 0.3 rad, 800 steps
  - official tolerances: 0.2 m / 0.15 rad, 500 steps
Every method sees identical start states (same seed -> same couch/goal/agent poses).
MAPPO checkpoint s is tested on test seed 777+s; baselines are tested on all three test seeds.

    .venv/bin/python scripts/compare_same_test.py --run mappo_l1l2_v10
"""
import argparse
import json
import math

import torch

from _common import ARTIFACTS
from src.env.wrappers import make_couch_env
from src.training.evaluate import heuristic_act_fn, policy_act_fn, random_act_fn, scripted_act_fn
from src.training.train import load_policy

TEST_SEEDS = (777, 778, 779)
BINS = [0, 30, 60, 90, 120, 150, 181]
TOLS = {"train": (0.3, 0.3, 800), "official": (0.2, 0.15, 500)}


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a success rate k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


@torch.no_grad()
def run(act_fn, seed, num_envs, ptol, rtol, steps, level=1, n_agents=2):
    env = make_couch_env(num_envs=num_envs, n_agents=n_agents, layout_level=level, seed=seed, max_steps=steps,
                         obs_mode="structured", success_pos_tol=ptol, success_rot_tol=rtol,
                         couch_mass=20.0, shape_aware_spawn=True)
    if hasattr(act_fn, "reset"):
        act_fn.reset()
    sc = env.scenario
    obs = env.reset()
    start_rot = torch.rad2deg(sc._compute_angular_error(sc.couch.state.rot, sc.target_rot)).reshape(-1).clone()
    succ = torch.zeros(num_envs, dtype=torch.bool)
    done = torch.zeros(num_envs, dtype=torch.bool)
    t_goal = torch.full((num_envs,), float("nan"))
    final_dist = torch.zeros(num_envs)
    final_rot = torch.zeros(num_envs)
    for t in range(steps):
        obs, _, dones, infos = env.step(act_fn(obs, env))
        info = infos[0]
        live = ~done
        hit = info["success"] & live
        succ |= hit
        t_goal = torch.where(hit, torch.full_like(t_goal, (t + 1) * sc.world.dt), t_goal)
        new_done = dones & live
        final_dist = torch.where(new_done, info["dist_to_goal"], final_dist)
        final_rot = torch.where(new_done, info["rot_err_to_goal"], final_rot)
        done |= dones
        if done.all():
            break
    final_dist = torch.where(done, final_dist, info["dist_to_goal"])
    final_rot = torch.where(done, final_rot, info["rot_err_to_goal"])
    return dict(start_rot=start_rot, succ=succ, t_goal=t_goal, final_dist=final_dist, final_rot=final_rot)


def cat(parts, k):
    return torch.cat([p[k] for p in parts])


def summarize(name, per_tol):
    out = {"method": name}
    for tol, parts in per_tol.items():
        s = cat(parts, "succ")
        k, n = int(s.sum()), len(s)
        lo, hi = wilson(k, n)
        tg = cat(parts, "t_goal")
        out[tol] = {
            "success": k / n, "ci95": [lo, hi], "episodes": n,
            "per_seed": [p["succ"].float().mean().item() for p in parts],
            "mean_final_dist_m": cat(parts, "final_dist").mean().item(),
            "mean_final_rot_err_deg": math.degrees(cat(parts, "final_rot").abs().mean().item()),
            "mean_time_to_goal_s": tg[~tg.isnan()].mean().item() if (~tg.isnan()).any() else float("nan"),
        }
        r0 = cat(parts, "start_rot")
        out[tol]["by_start_angle"] = [
            s[(r0 >= a) & (r0 < b)].float().mean().item() if ((r0 >= a) & (r0 < b)).any() else float("nan")
            for a, b in zip(BINS[:-1], BINS[1:])]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mappo_l1l2_v10", help="checkpoints/<run>_s{0,1,2}/latest.pt")
    ap.add_argument("--num_envs", type=int, default=300)
    ap.add_argument("--level", type=int, default=1, help="layout level (scripted baseline is skipped off L1)")
    args = ap.parse_args()

    methods = [("Random", lambda s: random_act_fn()),
               ("Heuristic (uses agent IDs)", lambda s: heuristic_act_fn()),
               ("Scripted privileged (global state)", lambda s: scripted_act_fn()),
               (f"MAPPO {args.run}", lambda s: policy_act_fn(
                   load_policy(f"checkpoints/{args.run}_s{s}/latest.pt"), deterministic=True))]
    if args.level != 1:   # scripted controller has no obstacle avoidance
        methods = [m for m in methods if not m[0].startswith("Scripted")]

    results = []
    for name, make in methods:
        per_tol = {}
        for tol, (ptol, rtol, steps) in TOLS.items():
            per_tol[tol] = [run(make(i), seed, args.num_envs, ptol, rtol, steps, args.level)
                            for i, seed in enumerate(TEST_SEEDS)]
        r = summarize(name, per_tol)
        results.append(r)
        print(f"{name:<36} train {r['train']['success']:6.1%} "
              f"[{r['train']['ci95'][0]:.1%}, {r['train']['ci95'][1]:.1%}]  "
              f"official {r['official']['success']:6.1%} "
              f"[{r['official']['ci95'][0]:.1%}, {r['official']['ci95'][1]:.1%}]", flush=True)

    path = ARTIFACTS / (f"same_test_comparison_{args.run}" + (f"_L{args.level}" if args.level != 1 else "") + ".json")
    path.write_text(json.dumps({"test": f"L{args.level}, 2 agents, couch_mass 20, shape-aware spawn, seeds 777-779 x "
                                f"{args.num_envs}", "tolerances": TOLS, "angle_bins_deg": BINS,
                                "results": results}, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
