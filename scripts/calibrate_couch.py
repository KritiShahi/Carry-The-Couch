#!/usr/bin/env python3
"""Couch-mass calibration: find the lightest couch that ONE agent cannot move to the goal but TWO can.

Physics: once the couch moves, floor friction resists with floor_friction * couch_mass (0.35 * m in simulator
units) and each agent pushes with at most 30, so the couch slides under one agent only if 0.35 * m < 30
(m < ~86 kg) and under two only if 0.35 * m < 60 (m < ~171 kg). A single agent may still turn the couch by pushing
a corner, so this is measured, not assumed.

L1 (open floor), seeds 30000-30002 x 100 episodes = 300 per setting (a seed range not used anywhere else).
Controllers:
  1 agent : scripted planner (sees the full state), v13 with one agent, random actions
  2-4     : scripted planner; v13 with 2 agents (trained at 20 kg)
Writes artifacts/couch_calibration.json.

    .venv/bin/python scripts/calibrate_couch.py
"""
import argparse
import json

from _common import ARTIFACTS
from eval_grid import rollout, summarize
from src.training.evaluate import policy_act_fn, random_act_fn, scripted_act_fn
from src.training.train import load_policy

SEEDS = (30000, 30001, 30002)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masses", type=float, nargs="+", default=[20, 60, 80, 100, 120, 140, 160])
    ap.add_argument("--num_envs", type=int, default=100)
    ap.add_argument("--run", default="mappo_l1_v13")
    args = ap.parse_args()
    v13 = [load_policy(f"checkpoints/{args.run}_s{s}/latest.pt") for s in range(3)]
    strong = dict(min_push_strength=0.8, min_rot_strength=0.8)    # pushes hard enough to beat heavy-couch friction
    cases = [("1 agent: scripted", 1, lambda s: scripted_act_fn()),
             ("1 agent: scripted full force", 1, lambda s: scripted_act_fn(**strong)),
             ("1 agent: v13", 1, lambda s: policy_act_fn(v13[s])),
             ("1 agent: random", 1, lambda s: random_act_fn()),
             ("2 agents: scripted", 2, lambda s: scripted_act_fn()),
             ("3 agents: scripted", 3, lambda s: scripted_act_fn()),
             ("4 agents: scripted", 4, lambda s: scripted_act_fn()),
             ("2 agents: scripted full force", 2, lambda s: scripted_act_fn(**strong)),
             ("3 agents: scripted full force", 3, lambda s: scripted_act_fn(**strong)),
             ("4 agents: scripted full force", 4, lambda s: scripted_act_fn(**strong)),
             ("2 agents: v13", 2, lambda s: policy_act_fn(v13[s]))]
    out = {"layout": "L1", "seeds": SEEDS, "episodes_per_setting": args.num_envs * len(SEEDS),
           "floor_friction": 0.35, "push_force_per_agent": 30.0, "results": []}
    path = ARTIFACTS / "couch_calibration.json"
    print(f"{'mass':>5} {'controller':<30} {'train':>7} {'official':>8} {'moved>0.5m':>10} {'median move':>11}")
    for m in args.masses:
        for name, n, make in cases:
            r = summarize([rollout(make(i), 1, n, seed, args.num_envs, m) for i, seed in enumerate(SEEDS)])
            r.update(couch_mass=m, controller=name, n_agents=n)
            out["results"].append(r)
            print(f"{m:5.0f} {name:<30} {r['train']['success']:7.1%} {r['official']['success']:8.1%} "
                  f"{r['couch_moved_over_0.5m']:10.1%} {r['median_max_couch_displacement_m']:9.2f} m", flush=True)
            path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
