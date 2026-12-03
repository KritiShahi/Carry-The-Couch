#!/usr/bin/env python3
"""Step-1 baseline: a trained policy with FROZEN weights on every layout (L1-L5) and team size (N = 1-12) on the
chosen couch mass, plus reference controllers.

Each cell: test seeds 777-779 x 300 episodes = 900 (checkpoint s on seed 777+s, as in compare_same_test.py), one
800-step rollout scored at training (0.3 m / 17 deg, 800 steps) and official (0.2 m / 8.6 deg, 500 steps)
tolerances, safe spawn on (no start overlaps). Also records couch displacement and official failure types.

Rows:
  <run> (<mass> kg couch)      every level x every N
  Heuristic (uses agent IDs)   every level x every N
  Scripted planner             L1 only (no obstacle avoidance), every N
  <run> (20 kg couch)          every level, N = 2, only when --couch_mass is not 20
                               (separates "heavier couch" from "new layout")

Run level groups in parallel, then merge:
    .venv/bin/python scripts/baseline_matrix.py --couch_mass 20 --levels 1 2 --tag a
    .venv/bin/python scripts/baseline_matrix.py --couch_mass 20 --levels 3 4 --tag b
    .venv/bin/python scripts/baseline_matrix.py --couch_mass 20 --levels 5 --tag c
    .venv/bin/python scripts/baseline_matrix.py --couch_mass 20 --merge a b c
"""
import argparse
import json

import torch

from _common import ARTIFACTS
from eval_grid import rollout, summarize
from src.training.evaluate import heuristic_act_fn, policy_act_fn, scripted_act_fn
from src.env.wrappers import LONG_ROUTE_MAX_STEPS
from src.training.train import load_policy

TEST_SEEDS = (777, 778, 779)


def cell(make, level, n, num_envs, mass, corridor_inset=False, env_extra=None):
    return summarize([rollout(make(i), level, n, seed, num_envs, mass, corridor_inset=corridor_inset,
                              env_extra=env_extra)
                      for i, seed in enumerate(TEST_SEEDS)])


def run(args):
    torch.set_num_threads(args.threads)
    pols = [load_policy(f"checkpoints/{args.run}_s{s}/latest.pt") for s in range(3)]
    ppo = lambda s: policy_act_fn(pols[s])                                   # noqa: E731
    rows = [(f"{args.run} ({args.couch_mass:g} kg couch)", ppo, args.couch_mass, args.levels, args.sizes),
            ("Heuristic (uses agent IDs)", lambda s: heuristic_act_fn(), args.couch_mass, args.levels, args.sizes),
            ("Scripted planner (full state)", lambda s: scripted_act_fn(), args.couch_mass,
             [lv for lv in args.levels if lv == 1], args.sizes)]
    if args.couch_mass != 20.0:   # 20 kg reference row is redundant when the main row is already at 20 kg
        rows.append((f"{args.run} (20 kg couch)", ppo, 20.0, args.levels, [2]))
    out = {"run": args.run, "couch_mass": args.couch_mass, "test_seeds": TEST_SEEDS,
           "corridor_inset": args.corridor_inset, "solid_walls": args.solid_walls, "long_routes": args.long_routes,
           "episodes_per_cell": args.num_envs * len(TEST_SEEDS), "results": []}
    path = ARTIFACTS / f"baseline_matrix_{args.run}_{args.couch_mass:g}kg{_inset(args)}_part_{args.tag}.json"
    for name, make, mass, levels, sizes in rows:
        for level in levels:
            for n in sizes:
                r = cell(make, level, n, args.num_envs, mass, args.corridor_inset, _extra(args))
                r.update(controller=name, level=level, n_agents=n, couch_mass=mass)
                out["results"].append(r)
                print(f"{name:<32} L{level} N{n:2d}: train {r['train']['success']:6.1%}  official "
                      f"{r['official']['success']:6.1%}  moved>0.5m {r['couch_moved_over_0.5m']:5.1%}", flush=True)
                path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path}")


def _extra(args):
    extra = {}
    if getattr(args, "solid_walls", False):
        extra["solid_walls"] = True
    if getattr(args, "long_routes", False):
        extra["max_steps_by_level"] = LONG_ROUTE_MAX_STEPS
    return extra


def _inset(args):
    tag = "_L3inset" if args.corridor_inset else ""
    tag += "_solid" if getattr(args, "solid_walls", False) else ""
    tag += "_long" if getattr(args, "long_routes", False) else ""
    return tag


def merge(args):
    if args.couch_mass is None:
        raise SystemExit("--couch_mass is required with --merge (it picks which part files to merge)")
    stem = f"baseline_matrix_{args.run}_{args.couch_mass:g}kg{_inset(args)}"
    parts = [json.loads((ARTIFACTS / f"{stem}_part_{t}.json").read_text()) for t in args.merge]
    out = {k: v for k, v in parts[0].items() if k != "results"}
    out["results"] = [r for p in parts for r in p["results"]]
    path = ARTIFACTS / f"{stem}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path} ({len(out['results'])} cells)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mappo_l1_v13")
    ap.add_argument("--couch_mass", type=float)
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--sizes", type=int, nargs="+", default=list(range(1, 13)))
    ap.add_argument("--num_envs", type=int, default=300)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--tag", default="all")
    ap.add_argument("--merge", nargs="+", help="merge the given part tags instead of running")
    ap.add_argument("--corridor_inset", action="store_true",
                    help="L3 couch start / goal moved inward (x ~ -1.6 / 1.6) so agents can push from behind")
    ap.add_argument("--solid_walls", action="store_true", help="walls the couch / agents can't pass through (v16)")
    ap.add_argument("--long_routes", action="store_true",
                    help="L2 and L5 get 1000 steps for both the official and training checks (LONG_ROUTE_MAX_STEPS)")
    args = ap.parse_args()
    if args.merge:
        merge(args)
    else:
        if args.couch_mass is None:
            ap.error("--couch_mass is required (use the value chosen by scripts/calibrate_couch.py)")
        run(args)


if __name__ == "__main__":
    main()
