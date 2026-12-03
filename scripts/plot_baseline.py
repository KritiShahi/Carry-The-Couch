#!/usr/bin/env python3
"""Heatmaps of the step-1 baseline: success by layout (rows) x team size (columns), one figure per tolerance.

    .venv/bin/python scripts/plot_baseline.py --couch_mass 20
Writes artifacts/figures/baseline_<run>_<mass>kg_{train,official}.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle               # noqa: E402

from _common import ARTIFACTS                          # noqa: E402

CMAP = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#0d366b"])
TITLES = {"train": "Training tolerance (0.3 m / 0.3 rad, 800 steps)",
          "official": "Official tolerance (0.2 m / 0.15 rad, 500 steps)"}
LEVELS = {1: "L1 open floor", 2: "L2 wall", 3: "L3 corridor", 4: "L4 gate", 5: "L5 L-corner"}


def grid(results, controller, tol, levels, sizes):
    cells = {(r["level"], r["n_agents"]): r[tol]["success"] for r in results if r["controller"] == controller}
    return [[cells.get((lv, n)) for n in sizes] for lv in levels]


def panel(ax, data, levels, sizes, title, trained=None):
    shown = [[float("nan") if v is None else v * 100 for v in row] for row in data]
    im = ax.imshow(shown, cmap=CMAP, vmin=0, vmax=100, aspect="auto")
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            if v is None:
                continue
            ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > 0.55 else "#1a1a1a")
    ax.set_xticks(range(len(sizes)), [str(n) for n in sizes])
    ax.set_yticks(range(len(levels)), [LEVELS[lv] for lv in levels])
    ax.set_xlabel("Team size N")
    ax.set_title(title, fontsize=10, loc="left")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if trained:
        i, j = levels.index(trained[0]), sizes.index(trained[1])
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#e8590c", lw=2))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="mappo_l1_v13")
    ap.add_argument("--couch_mass", type=float, required=True)
    args = ap.parse_args()
    d = json.loads((ARTIFACTS / f"baseline_matrix_{args.run}_{args.couch_mass:g}kg.json").read_text())
    res = d["results"]
    levels, sizes = [1, 2, 3, 4, 5], list(range(1, 13))
    main_row = f"{args.run} ({args.couch_mass:g} kg couch)"
    out_dir = ARTIFACTS / "figures"
    out_dir.mkdir(exist_ok=True)
    for tol in ("train", "official"):
        fig, axes = plt.subplots(1, 3, figsize=(17, 3.6), gridspec_kw={"width_ratios": [12, 12, 0.4]})
        panel(axes[0], grid(res, main_row, tol, levels, sizes), levels, sizes,
              f"{args.run}, frozen weights (outlined: trained setting L1, N=2)", trained=(1, 2))
        im = panel(axes[1], grid(res, "Heuristic (uses agent IDs)", tol, levels, sizes), levels, sizes,
                   "Heuristic baseline (uses agent IDs)")
        axes[1].set_yticklabels([])
        cb = fig.colorbar(im, cax=axes[2])
        cb.set_label("Success %")
        cb.outline.set_visible(False)
        fig.suptitle(f"{TITLES[tol]} - {args.couch_mass:g} kg couch, 900 episodes per cell "
                     f"(L3 start is outside the arena edge; see notes)", fontsize=11, x=0.01, ha="left")
        fig.tight_layout()
        path = out_dir / f"baseline_{args.run}_{args.couch_mass:g}kg_{tol}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
