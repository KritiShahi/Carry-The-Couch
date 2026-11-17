#!/usr/bin/env python3
"""Result figures (1-4; figure 5 needs the v1-v9 test, currently skipped) for the L1/L2 MAPPO runs -> artifacts/figures/*.png (+ figure_data.md, the numbers behind them).

    .venv/bin/python scripts/plot_results.py

Inputs (all produced earlier):
  artifacts/same_test_comparison_mappo_l1l2_v10.json / _v10_L2.json / _v12.json / _v12_L2.json   (900-episode test)
  artifacts/same_test_L1_versions_v1_v9.json                                                   (same test, v1-v9)
  runs/mappo_l1l2_v10_s*/metrics.csv, runs/mappo_l1l2_v11_s*/{metrics,eval}.csv, runs/mappo_l1l2_v12_s*/{metrics,eval}.csv
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _common import ARTIFACTS, PROJECT_ROOT

OUT = ARTIFACTS / "figures"
OUT.mkdir(exist_ok=True)
RUNS = PROJECT_ROOT / "runs"

# ---- palette (validated categorical slots 1-3 + neutral; text never uses series colours)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9893"
BLUE_LIGHT, BLUE_DARK = "#86b6ef", "#104281"
METHOD_COLOR = {"Random": GRAY, "Heuristic": ORANGE, "MAPPO v10": BLUE_LIGHT, "MAPPO v12": BLUE, "Scripted": AQUA}
SEED_COLOR = [BLUE_LIGHT, BLUE, BLUE_DARK]
ANGLE_LABELS = ["0–30", "30–60", "60–90", "90–120", "120–150", "150–180"]
TOL_TITLE = {"train": "Training tolerances (0.3 m, 17°)", "official": "Official tolerances (0.2 m, 8.6°)"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": GRID,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "legend.frameon": False, "lines.linewidth": 2, "lines.solid_capstyle": "round",
})
DATA_MD = ["# Numbers behind the figures\n"]


def load(name):
    return json.loads((ARTIFACTS / name).read_text())


def results(name):
    """method label -> result dict, from a compare_same_test JSON."""
    out = {}
    for r in load(name)["results"]:
        m = r["method"]
        key = ("Random" if m.startswith("Random") else "Heuristic" if m.startswith("Heuristic")
               else "Scripted" if m.startswith("Scripted") else m)
        out[key] = r
    return out


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def col(rows, k):
    return np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows])


def rolling_nanmean(x, w=25):
    out = np.full_like(x, np.nan)
    for i in range(len(x)):
        seg = x[max(0, i - w + 1): i + 1]
        if np.isfinite(seg).any():
            out[i] = np.nanmean(seg)
    return out


def spread(ys, gap):
    """Nudge end-label y positions apart so they never overlap (keeps their order)."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def pct_axis(ax, top=1.0):
    ax.set_ylim(0, top)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def save(fig, name, caption):
    fig.text(0.01, 0.005, caption, ha="left", va="bottom", fontsize=8, color=INK2, wrap=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


# =============================================================== 1. head-to-head comparison
def fig_comparison():
    l1_v10, l1_v12 = results("same_test_comparison_mappo_l1l2_v10.json"), results("same_test_comparison_mappo_l1l2_v12.json")
    l2_v10, l2_v12 = results("same_test_comparison_mappo_l1l2_v10_L2.json"), results("same_test_comparison_mappo_l1l2_v12_L2.json")
    levels = {
        "L1 (open floor)": {"Random": l1_v12["Random"], "Heuristic": l1_v12["Heuristic"],
                            "MAPPO v10": l1_v10["MAPPO mappo_l1l2_v10"], "MAPPO v12": l1_v12["MAPPO mappo_l1l2_v12"],
                            "Scripted": l1_v12["Scripted"]},
        "L2 (dividing wall)": {"Random": l2_v12["Random"], "Heuristic": l2_v12["Heuristic"],
                               "MAPPO v10": l2_v10["MAPPO mappo_l1l2_v10"], "MAPPO v12": l2_v12["MAPPO mappo_l1l2_v12"]},
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey=True)
    DATA_MD.append("## Figure 1: success on the same 900 test episodes\n\n| Level | Method | Tolerance | Success | 95% CI | Seeds |\n|---|---|---|---|---|---|")
    for i, (lvl, methods) in enumerate(levels.items()):
        for j, tol in enumerate(("train", "official")):
            ax = axes[i, j]
            names = list(methods)
            x = np.arange(len(names))
            for k, n in enumerate(names):
                r = methods[n][tol]
                lo, hi = r["ci95"]
                ax.bar(k, r["success"], width=0.55, color=METHOD_COLOR[n], edgecolor=SURFACE, linewidth=2, zorder=2)
                ax.errorbar(k, r["success"], yerr=[[max(r["success"] - lo, 0)], [max(hi - r["success"], 0)]], color=INK, lw=1,
                            capsize=3, zorder=3)
                if n.startswith("MAPPO"):   # per-seed dots: seed spread is the real uncertainty
                    ax.scatter(np.full(3, k) + np.array([-0.12, 0, 0.12]), r["per_seed"], s=22, color=INK,
                               edgecolor=SURFACE, linewidth=1.5, zorder=4)
                ax.text(k, hi + 0.025, f"{r['success']:.0%}", ha="center", va="bottom", fontsize=9, color=INK)
                DATA_MD.append(f"| {lvl} | {n} | {tol} | {r['success']:.1%} | {lo:.1%}–{hi:.1%} | "
                               + (" / ".join(f"{s:.0%}" for s in r["per_seed"]) if n.startswith("MAPPO") else "–") + " |")
            ax.set_xticks(x, names)
            ax.grid(axis="x", visible=False)
            pct_axis(ax, 1.08)
            ax.set_title(f"{lvl} · {TOL_TITLE[tol]}", loc="left")
            if j == 0:
                ax.set_ylabel("Success rate")
        if i == 1:   # scripted controller has no obstacle avoidance
            for j in range(2):
                axes[i, j].text(4, 0.03, "n/a\n(no obstacle\navoidance)", ha="center", va="bottom", fontsize=8, color=INK2)
                axes[i, j].set_xlim(-0.6, 4.6)
                axes[i, j].set_xticks(range(5), names + ["Scripted"])
    fig.suptitle("MAPPO vs. baselines on identical test episodes", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    save(fig, "fig1_comparison.png",
         "900 episodes per bar (test seeds 777–779 × 300), 2 agents, 20 kg couch. Error bars: 95% Wilson interval over episodes. "
         "Black dots: each MAPPO training seed (the larger source of uncertainty). Scripted controller sees the global state; "
         "Heuristic uses agent IDs; MAPPO's actor uses only each agent's local observation.")
    DATA_MD.append("")


# =============================================================== 2. learning curves
def fig_learning_curves():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, run, title, level in ((axes[0], "mappo_l1l2_v10", "v10 learning L1 (from scratch)", 1),
                                  (axes[1], "mappo_l1l2_v12", "v12 learning L2 (warm start from v10)", 2)):
        ends = []
        for s in range(3):
            rows = [r for r in read_csv(RUNS / f"{run}_s{s}" / "metrics.csv") if int(r["level"]) == level]
            steps = col(rows, "agent_steps") / 1e6
            succ = rolling_nanmean(col(rows, "success_rate"))
            ax.plot(steps, succ, color=SEED_COLOR[s], lw=1.6)
            end = np.where(np.isfinite(succ))[0][-1]
            ends.append((steps[end], succ[end]))
        for s, ((xe, ye), yl) in enumerate(zip(ends, spread([e[1] for e in ends], 0.05))):
            ax.text(xe + 0.3, yl, f"seed {s}", va="center", fontsize=8, color=INK2)
        steps, succ, end = ends[2][0], ends[2][1], None
        if run.endswith("v12"):
            ax.annotate("passed 70% target,\nstopped early", (steps, succ), xytext=(steps + 3, 0.95),
                        fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
        if run.endswith("v10"):   # spawn curriculum boundaries (150 + 150 iterations)
            rows0 = read_csv(RUNS / f"{run}_s0" / "metrics.csv")
            for it in (150, 300):
                xb = float(rows0[it - 1]["agent_steps"]) / 1e6
                ax.axvline(xb, color=INK2, lw=0.8, ls=(0, (2, 2)))
            ax.text(float(rows0[74]["agent_steps"]) / 1e6, 1.02, "spawn\nbehind", ha="center", fontsize=8, color=INK2)
            ax.text(float(rows0[224]["agent_steps"]) / 1e6, 1.02, "50%\nbehind", ha="center", fontsize=8, color=INK2)
            ax.text(float(rows0[700]["agent_steps"]) / 1e6, 1.02, "normal spawn", ha="center", fontsize=8, color=INK2)
        ax.set_title(title, loc="left", pad=22)
        ax.set_xlabel("Agent-steps (millions)")
        pct_axis(ax)
    axes[0].set_ylabel("Training-episode success\n(25-iteration rolling mean)")
    fig.suptitle("Learning curves, 3 seeds each", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    save(fig, "fig2_learning_curves.png",
         "Success of finished training episodes at training tolerances (0.3 m, 17°), with exploration noise on; "
         "early in a run the first episodes to finish are mostly successes, so the first points read high. "
         "v10's L1 curves were still rising when its learning-rate schedule ended.")


# =============================================================== 3. success by starting angle
def fig_by_angle():
    l1_v10, l1_v12 = results("same_test_comparison_mappo_l1l2_v10.json"), results("same_test_comparison_mappo_l1l2_v12.json")
    l2_v10, l2_v12 = results("same_test_comparison_mappo_l1l2_v10_L2.json"), results("same_test_comparison_mappo_l1l2_v12_L2.json")
    panels = {"L1": {"Heuristic": l1_v12["Heuristic"], "Scripted": l1_v12["Scripted"],
                     "MAPPO v10": l1_v10["MAPPO mappo_l1l2_v10"], "MAPPO v12": l1_v12["MAPPO mappo_l1l2_v12"]},
              "L2": {"Heuristic": l2_v12["Heuristic"], "MAPPO v10": l2_v10["MAPPO mappo_l1l2_v10"],
                     "MAPPO v12": l2_v12["MAPPO mappo_l1l2_v12"]}}
    style = {"Heuristic": dict(color=ORANGE, marker="o"), "Scripted": dict(color=AQUA, marker="s"),
             "MAPPO v10": dict(color=BLUE_LIGHT, marker="o", ls=(0, (4, 2))), "MAPPO v12": dict(color=BLUE, marker="o")}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey=True)
    DATA_MD.append("## Figure 3: success by starting angle error (degrees)\n\n| Level | Tolerance | Method | "
                   + " | ".join(ANGLE_LABELS) + " |\n|---|---|---|" + "---|" * 6)
    x = np.arange(6)
    for i, (lvl, methods) in enumerate(panels.items()):
        for j, tol in enumerate(("train", "official")):
            ax = axes[i, j]
            lab_y = spread([r[tol]["by_start_angle"][-1] for r in methods.values()], 0.055)
            for (n, r), yl in zip(methods.items(), lab_y):
                y = r[tol]["by_start_angle"]
                ax.plot(x, y, ms=6, mec=SURFACE, mew=1.5, label=n, **style[n])
                ax.text(5.15, yl, n, va="center", fontsize=8, color=INK2)
                DATA_MD.append(f"| {lvl} | {tol} | {n} | " + " | ".join(f"{v:.0%}" for v in y) + " |")
            ax.set_xticks(x, ANGLE_LABELS)
            ax.set_xlim(-0.3, 6.1)
            pct_axis(ax)
            ax.set_title(f"{lvl} · {TOL_TITLE[tol]}", loc="left")
            if i == 1:
                ax.set_xlabel("Starting angle error between couch and goal (°)")
            if j == 0:
                ax.set_ylabel("Success rate")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=4, bbox_to_anchor=(0.99, 0.995))
    fig.suptitle("Success by how far the couch must rotate", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, "fig3_by_start_angle.png",
         "Same 900 test episodes, split into six bins of about 150 episodes each (each point ±~8 percentage points). "
         "Random is ~0% everywhere and omitted. Scripted controller is L1 only (no obstacle avoidance).")
    DATA_MD.append("")


# =============================================================== 4. wall penalty: v11 vs v12
def fig_wall_penalty():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    runs = (("mappo_l1l2_v11", "v11 · wall penalty 0.6", ORANGE), ("mappo_l1l2_v12", "v12 · wall penalty 0.05", BLUE))
    max_it = 225   # all three seeds of both runs exist up to here (v11 was stopped at ~145, v12 seed 2 ended at 225)
    for run, label, c in runs:
        series = {"success_rate": [], "final_dist": []}
        for s in range(3):
            rows = read_csv(RUNS / f"{run}_s{s}" / "metrics.csv")[:max_it]
            for k in series:
                series[k].append(rolling_nanmean(col(rows, k), 10))
        n = min(len(a) for a in series["success_rate"])
        it = np.arange(1, n + 1)
        for ax, k in zip(axes[:2], series):
            m = np.nanmean([a[:n] for a in series[k]], axis=0)
            lo = np.nanmin([a[:n] for a in series[k]], axis=0)
            hi = np.nanmax([a[:n] for a in series[k]], axis=0)
            ax.fill_between(it, lo, hi, color=c, alpha=0.12, lw=0)
            ax.plot(it, m, color=c, label=label)
            ax.text(it[-1] + 3, m[-1], label.split(" ·")[0], va="center", fontsize=8, color=INK2)
        # L1 practice checks (50 episodes each)
        pts = {}
        for s in range(3):
            for r in read_csv(RUNS / f"{run}_s{s}" / "eval.csv"):
                if r["phase"].endswith("practice"):
                    pts.setdefault(int(r["iter"]), []).append(float(r["success_rate"]))
        its = sorted(pts)
        axes[2].plot(its, [np.mean(pts[i]) for i in its], color=c, marker="o", ms=7, mec=SURFACE, mew=1.5, label=label)
        for i in its:
            axes[2].scatter([i] * len(pts[i]), pts[i], s=12, color=c, alpha=0.5, lw=0)
    v10 = np.mean(results("same_test_comparison_mappo_l1l2_v10.json")["MAPPO mappo_l1l2_v10"]["train"]["per_seed"])
    axes[2].axhline(v10, color=INK2, lw=1, ls=(0, (3, 2)))
    axes[2].text(600, v10 + 0.02, f"v10 before L2 training ({v10:.0%})", ha="right", fontsize=8, color=INK2)
    axes[0].set_title("L2 training success", loc="left")
    axes[1].set_title("L2 couch distance to goal at episode end", loc="left")
    axes[2].set_title("L1 success while training on L2", loc="left")
    pct_axis(axes[0])
    axes[1].set_ylim(0, 3.6)
    axes[1].axhline(3.5, color=INK2, lw=0.8, ls=(0, (2, 2)))
    axes[1].text(5, 3.38, "≈ start distance (couch not moved)", fontsize=8, color=INK2, va="top")
    axes[1].set_ylabel("metres")
    pct_axis(axes[2])
    for ax in axes[:2]:
        ax.set_xlabel("Iteration of L2 training")
    axes[2].set_xlabel("Iteration of L2 training (50-episode checks)")
    axes[0].legend(loc="upper right")
    fig.suptitle("Why the wall penalty mattered: v11 stopped moving the couch, v12 learned L2 and kept L1",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    save(fig, "fig4_wall_penalty_v11_vs_v12.png",
         "Both runs start from v10's weights with 50% L1 practice; only the wall penalty differs. Lines: mean of 3 seeds "
         "(10-iteration rolling mean), band: min–max across seeds; first 225 iterations shown (v11 was stopped at ~145). "
         "Right: large dots = mean of the seeds' 50-episode L1 checks, small dots = individual seeds (after iteration 225 only seeds 0 and 1); dashed line = v10 on the 900-episode test.")


# =============================================================== 5. version progression
def fig_progression():
    vers = load("same_test_L1_versions_v1_v9.json")
    vers["v10"] = {t: results("same_test_comparison_mappo_l1l2_v10.json")["MAPPO mappo_l1l2_v10"][t] for t in ("train", "official")}
    vers["v12"] = {t: results("same_test_comparison_mappo_l1l2_v12.json")["MAPPO mappo_l1l2_v12"][t] for t in ("train", "official")}
    change = {"v1": "gated contact\nbonus, 20 kg", "v2": "rotation\nweight 8", "v3": "rotation\nweight 4",
              "v4": "longer L1,\nmore replay", "v5": "L1 only", "v6": "positioning\nreward +\nspawn behind",
              "v7": "near-goal\nrotation +\nclean spawn", "v8": "rotation\ncurriculum", "v9": "gamma\n0.995",
              "v10": "1,200\niterations", "v12": "L2 training\n+ L1 practice"}
    names = list(change)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12, 5))
    DATA_MD.append("## Figure 5: L1 success by version (same 900 test episodes, latest checkpoint)\n\n"
                   "| Version | Change | Training tol. | Official tol. | Seeds (training tol.) |\n|---|---|---|---|---|")
    for tol, c, mk in (("train", BLUE, "o"), ("official", ORANGE, "s")):
        y = np.array([vers[n][tol]["success"] for n in names])
        lo = np.array([vers[n][tol]["ci95"][0] for n in names])
        hi = np.array([vers[n][tol]["ci95"][1] for n in names])
        ax.plot(x, y, color=c, lw=1.2, alpha=0.6, zorder=2)
        ax.errorbar(x, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], fmt="none", ecolor=c, lw=1, capsize=0, zorder=2)
        ax.scatter(x, y, s=55, color=c, marker=mk, edgecolor=SURFACE, linewidth=2, zorder=3, label=TOL_TITLE[tol])
        for n in ("v7", "v10", "v12"):
            k = names.index(n)
            ax.text(k, y[k] + 0.045, f"{y[k]:.0%}", ha="center", fontsize=9, color=INK)
    for n in names:
        DATA_MD.append(f"| {n} | {change[n].replace(chr(10), ' ')} | {vers[n]['train']['success']:.1%} | "
                       f"{vers[n]['official']['success']:.1%} | " + " / ".join(f"{s:.0%}" for s in vers[n]["train"]["per_seed"]) + " |")
    ax.axvspan(-0.5, 3.5, color=GRID, alpha=0.35, lw=0, zorder=0)
    ax.text(1.5, 0.93, "checkpoint taken after L2 training\n(L1 skill partly forgotten)", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, [f"{n}\n{change[n]}" for n in names], fontsize=8)
    ax.grid(axis="x", visible=False)
    pct_axis(ax)
    ax.set_ylabel("L1 success rate")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88))
    fig.suptitle("L1 success across versions: what each change did", x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    save(fig, "fig5_version_progression.png",
         "Every version re-tested on the same 900 L1 episodes (20 kg couch, shape-aware spawn) from its final checkpoint, "
         "mean of 3 seeds; bars = 95% interval over episodes. v1–v6 were trained with the older spawn, so they are tested "
         "slightly off their training distribution. v11 (stopped L2 run) is omitted.")
    DATA_MD.append("")


if __name__ == "__main__":
    fig_comparison()
    fig_learning_curves()
    fig_by_angle()
    fig_wall_penalty()
    # fig_progression()   # needs artifacts/same_test_L1_versions_v1_v9.json (v1-v9 on the same test); skipped for now
    (OUT / "figure_data.md").write_text("\n".join(DATA_MD) + "\n")
    print("wrote", OUT / "figure_data.md")
