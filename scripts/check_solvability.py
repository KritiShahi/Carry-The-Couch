#!/usr/bin/env python3
"""Milestone 2 Sec. 1.4: is Level 1 solvable within the time limit at all?

Runs the PRIVILEGED scripted controller (global state + agent indices; reference only) on the
50 L1 validation seeds for several (max_steps, tolerance) settings and writes
artifacts/m2_solvability_L1.json.
"""
import argparse
import json

from _common import ARTIFACTS
from src.training.evaluate import run_episodes, scripted_act_fn

SETTINGS = [
    {"max_steps": 500, "pos_tol": 0.2, "rot_tol": 0.15, "label": "official"},
    {"max_steps": 800, "pos_tol": 0.2, "rot_tol": 0.15, "label": "longer horizon"},
    {"max_steps": 800, "pos_tol": 0.3, "rot_tol": 0.3, "label": "curriculum (Phase 2A-2F)"},
    {"max_steps": 1500, "pos_tol": 0.3, "rot_tol": 0.3, "label": "very long horizon"},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team_sizes", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--num_envs", type=int, default=50)
    args = ap.parse_args()
    rows = []
    for n in args.team_sizes:
        for s in SETTINGS:
            m = run_episodes(scripted_act_fn(), level=1, n_agents=n, num_envs=args.num_envs,
                             max_steps=s["max_steps"], pos_tol=s["pos_tol"], rot_tol=s["rot_tol"])
            m["setting"] = s["label"]
            rows.append(m)
            print(f"N={n} {s['label']:<26} steps={s['max_steps']:<5} tol=({s['pos_tol']},{s['rot_tol']}) "
                  f"success={m['success_rate']:.2f} final_dist={m['mean_final_dist']:.2f} "
                  f"final_rot={m['mean_final_rot_err']:.2f}")
    out = ARTIFACTS / "m2_solvability_L1.json"
    out.write_text(json.dumps({
        "controller": "ScriptedPrivilegedController (privileged: global state + agent indices; reference only)",
        "level": 1, "results": rows}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
