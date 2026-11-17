#!/usr/bin/env python3
"""Milestone 2 Sec. 6.1: MAPPO / IPPO vs heuristic vs random vs scripted, same validation seeds.

Example:
    python scripts/compare_baselines.py --policy MAPPO=checkpoints/<run>/latest.pt \
        --policy IPPO=checkpoints/<ippo_run>/latest.pt --levels 1 2 3 4
"""
import argparse
import csv
import json
import math

from _common import ARTIFACTS
from src.training.evaluate import (heuristic_act_fn, policy_act_fn, random_act_fn, run_episodes,
                                   scripted_act_fn)
from src.training.train import load_policy

COLS = ["method", "level", "n_agents", "success_rate", "mean_time_to_goal_s", "mean_final_dist",
        "mean_final_rot_err", "wall_contact_rate", "deadlock_rate"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", action="append", default=[], help="NAME=path/to/checkpoint.pt")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--team_sizes", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--num_envs", type=int, default=50)
    ap.add_argument("--max_steps", type=int, default=500)
    ap.add_argument("--pos_tol", type=float, default=0.2)
    ap.add_argument("--rot_tol", type=float, default=0.15)
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _curriculum_tols")
    args = ap.parse_args()

    methods = [("Random", random_act_fn, None),
               ("Heuristic (uses agent IDs)", heuristic_act_fn, None),
               ("Scripted privileged (L1 only)", scripted_act_fn, [1])]
    for spec in args.policy:
        name, path = spec.split("=", 1)
        pol = load_policy(path)
        methods.append((name, (lambda p=pol: policy_act_fn(p, deterministic=True)), None))

    rows = []
    for name, make_fn, only_levels in methods:
        for level in args.levels:
            if only_levels and level not in only_levels:
                continue
            for n in args.team_sizes:
                m = run_episodes(make_fn(), level=level, n_agents=n, num_envs=args.num_envs,
                                 max_steps=args.max_steps, pos_tol=args.pos_tol, rot_tol=args.rot_tol)
                m["method"] = name
                rows.append(m)
                print(f"{name:<32} L{level} N{n}: success {m['success_rate']:.2f} "
                      f"final_dist {m['mean_final_dist']:.2f} wall {m['wall_contact_rate']:.2f}", flush=True)

    csv_path = ARTIFACTS / f"m2_baseline_comparison{args.tag}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    fmt = lambda v: "-" if (isinstance(v, float) and math.isnan(v)) else (f"{v:.2f}" if isinstance(v, float) else str(v))
    md = [f"# Milestone 2 baseline comparison\n",
          f"Validation seeds (10000 + 100*level + N), {args.num_envs} episodes per cell, "
          f"max_steps={args.max_steps}, tolerances=({args.pos_tol} m, {args.rot_tol} rad).\n",
          "Heuristic uses `agent_idx` to assign contact slots (identity input). "
          "Scripted controller is privileged (global state) and has no obstacle avoidance.\n",
          "| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
    md += ["| " + " | ".join(fmt(r[c]) for c in COLS) + " |" for r in rows]
    (ARTIFACTS / f"m2_baseline_comparison{args.tag}.md").write_text("\n".join(md) + "\n")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
