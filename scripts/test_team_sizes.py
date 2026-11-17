#!/usr/bin/env python3
"""Test one trained policy (trained with 2 agents) on larger teams, on the same test episodes as compare_same_test.py.

    .venv/bin/python scripts/test_team_sizes.py --run mappo_l1l2_v12 --levels 1 2 --sizes 3 4 5 6 7 8 9 10 11 12

Per level and team size: 3 test seeds (777-779) x 300 episodes, checkpoint s tested on seed 777+s, at training
(0.3 m / 0.3 rad, 800 steps) and official (0.2 m / 0.15 rad, 500 steps) tolerances. Also reports how often agents
start overlapping each other or the couch, since large teams may not fit around the couch at spawn.
Writes artifacts/team_size_test_<run>.json.
"""
import argparse
import json

import torch

from _common import ARTIFACTS
from compare_same_test import TEST_SEEDS, TOLS, run, summarize
from src.env.wrappers import make_couch_env
from src.training.evaluate import policy_act_fn
from src.training.train import load_policy


@torch.no_grad()
def spawn_overlap(level, n, num_envs=300, seed=777):
    """Fraction of episodes whose start has two agents overlapping each other."""
    env = make_couch_env(num_envs=num_envs, n_agents=n, layout_level=level, seed=seed, max_steps=10,
                         obs_mode="structured", couch_mass=20.0, shape_aware_spawn=True)
    env.reset()
    ags = env.scenario.world.agents
    pos = torch.stack([a.state.pos for a in ags], 1)                       # [B, n, 2]
    r = ags[0].shape.radius
    d = torch.cdist(pos, pos) + torch.eye(n) * 1e9
    return (d.amin(dim=(1, 2)) < 2 * r - 1e-3).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mappo_l1l2_v12")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--sizes", type=int, nargs="+", default=list(range(3, 13)))
    ap.add_argument("--num_envs", type=int, default=300)
    args = ap.parse_args()
    policies = [load_policy(f"checkpoints/{args.run}_s{s}/latest.pt") for s in range(3)]
    out = {"run": args.run, "test": "same as compare_same_test.py, varying team size", "results": []}
    path = ARTIFACTS / f"team_size_test_{args.run}.json"
    for level in args.levels:
        for n in args.sizes:
            ov = spawn_overlap(level, n)
            per_tol = {tol: [run(policy_act_fn(policies[i]), seed, args.num_envs, p, r, st, level, n)
                             for i, seed in enumerate(TEST_SEEDS)] for tol, (p, r, st) in TOLS.items()}
            s = summarize(f"L{level} N{n}", per_tol)
            s.update(level=level, n_agents=n, start_overlap_rate=ov)
            out["results"].append(s)
            print(f"L{level} N{n:2d}: train {s['train']['success']:6.1%} "
                  f"(seeds {' / '.join(f'{v:.0%}' for v in s['train']['per_seed'])})  "
                  f"official {s['official']['success']:6.1%}  "
                  f"final dist {s['train']['mean_final_dist_m']:.2f} m  start overlap {ov:.0%}", flush=True)
            path.write_text(json.dumps(out, indent=2))   # save as we go
    print("wrote", path)


if __name__ == "__main__":
    main()
