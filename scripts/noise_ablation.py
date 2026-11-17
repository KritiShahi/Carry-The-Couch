#!/usr/bin/env python3
"""Milestone 2 Sec. 6.2: symmetry breaking via private noise.

Two modes (both write artifacts/m2_noise_ablation.{csv,png}):
  * eval-time sweep (default): one trained checkpoint, evaluated with sigma in {0, .01, .05, .1}
    on (a) the deterministic SymmetricDeadlockLayout and (b) L1 validation seeds.
  * train-time ablation: pass --runs sigma=checkpoint ... for policies TRAINED with different sigma
    (train them with `python -m src.training.train --noise_sigma 0.0 --seed k`).
Deadlock = couch moves < 0.05 m over any 100-step window before success.
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _common import ARTIFACTS
from src.env.layouts import LayoutConfig, SymmetricDeadlockLayout
from src.training.evaluate import policy_act_fn, run_episodes
from src.training.train import load_policy


def evaluate(policy, sigma, args):
    out = []
    for case in ("symmetric", "L1"):
        layout = SymmetricDeadlockLayout(LayoutConfig(level=1)) if case == "symmetric" else None
        for n in args.team_sizes:
            m = run_episodes(policy_act_fn(policy, deterministic=True), level=1, n_agents=n,
                             num_envs=args.num_envs, max_steps=args.max_steps, pos_tol=args.pos_tol,
                             rot_tol=args.rot_tol, noise_sigma=sigma, layout=layout)
            m["case"] = case
            out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", help="eval-time sweep over sigma for one policy")
    ap.add_argument("--runs", nargs="*", default=[], help="train-time ablation: sigma=checkpoint")
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.01, 0.05, 0.1])
    ap.add_argument("--team_sizes", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--num_envs", type=int, default=50)
    ap.add_argument("--max_steps", type=int, default=800)
    ap.add_argument("--pos_tol", type=float, default=0.3)
    ap.add_argument("--rot_tol", type=float, default=0.3)
    args = ap.parse_args()

    rows = []
    if args.checkpoint:
        pol = load_policy(args.checkpoint)
        for s in args.sigmas:
            for m in evaluate(pol, s, args):
                m["mode"] = "eval-time sigma"
                rows.append(m)
                print(f"eval sigma={s:<5} {m['case']:<9} N{m['n_agents']}: success {m['success_rate']:.2f} "
                      f"deadlock {m['deadlock_rate']:.2f}", flush=True)
    for spec in args.runs:
        s, path = spec.split("=", 1)
        pol = load_policy(path)
        for m in evaluate(pol, float(s), args):
            m["mode"] = "train-time sigma"
            rows.append(m)
            print(f"train sigma={s:<5} {m['case']:<9} N{m['n_agents']}: success {m['success_rate']:.2f} "
                  f"deadlock {m['deadlock_rate']:.2f}", flush=True)
    if not rows:
        ap.error("pass --checkpoint and/or --runs")

    cols = ["mode", "case", "noise_sigma", "n_agents", "success_rate", "deadlock_rate", "mean_final_dist"]
    with open(ARTIFACTS / "m2_noise_ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ["deadlock_rate", "success_rate"]):
        for mode in sorted({r["mode"] for r in rows}):
            for case in ("symmetric", "L1"):
                for n in args.team_sizes:
                    pts = sorted((r["noise_sigma"], r[metric]) for r in rows
                                 if r["mode"] == mode and r["case"] == case and r["n_agents"] == n)
                    if pts:
                        ax.plot(*zip(*pts), marker="o", label=f"{mode} | {case} | N={n}")
        ax.set_xlabel("private noise sigma")
        ax.set_ylabel(metric.replace("_", " "))
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle("Milestone 2: symmetry breaking via private noise")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "m2_noise_ablation.png", dpi=150)
    print("wrote artifacts/m2_noise_ablation.{csv,png}")


if __name__ == "__main__":
    main()
