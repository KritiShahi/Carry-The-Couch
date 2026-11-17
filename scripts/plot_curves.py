#!/usr/bin/env python3
"""Plot training curves for one or more runs -> artifacts/m2_training_curves.png.

Several runs with the same label prefix (e.g. seeds) are drawn as mean +/- std.
Example: python scripts/plot_curves.py runs/mappo_s0 runs/mappo_s1 runs/mappo_s2
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _common import ARTIFACTS

PANELS = [("ep_return", "episode return (unscaled)"), ("success_rate", "train success rate"),
          ("final_dist", "final couch-goal distance (m)"), ("entropy", "policy entropy"),
          ("explained_variance", "critic explained variance"), ("approx_kl", "approx KL")]


def read(run_dir):
    with open(Path(run_dir) / "metrics.csv") as f:
        rows = list(csv.DictReader(f))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=str(ARTIFACTS / "m2_training_curves.png"))
    ap.add_argument("--smooth", type=int, default=5)
    args = ap.parse_args()

    groups = defaultdict(list)
    for r in args.runs:
        label = Path(r).name.rsplit("_s", 1)[0]
        groups[label].append(read(r))

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for (key, title), ax in zip(PANELS, axes.flat):
        for label, runs in groups.items():
            L = min(len(x) for x in runs)
            steps = np.array([float(runs[0][i]["agent_steps"]) for i in range(L)])
            ys = np.array([[float(x[i][key]) if x[i][key] not in ("", "nan") else np.nan for i in range(L)] for x in runs])
            if args.smooth > 1:
                k = np.ones(args.smooth) / args.smooth
                ys = np.array([np.convolve(np.nan_to_num(y, nan=np.nanmean(y) if np.isfinite(y).any() else 0), k, mode="same") for y in ys])
            m, s = ys.mean(0), ys.std(0)
            ax.plot(steps, m, label=f"{label} (n={len(runs)})")
            if len(runs) > 1:
                ax.fill_between(steps, m - s, m + s, alpha=0.2)
        # phase boundaries from the first run
        first = list(groups.values())[0][0]
        prev = None
        for row in first:
            if row["phase"] != prev and prev is not None:
                ax.axvline(float(row["agent_steps"]), color="gray", ls=":", lw=0.8)
            prev = row["phase"]
        ax.set_title(title)
        ax.set_xlabel("agent steps")
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Milestone 2: shared-policy MAPPO training curves (dotted lines = curriculum phase changes)")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
