#!/usr/bin/env python3
"""Carry the Couch Together: Baseline Showcase Demo Runner.

Generates high-resolution overhead rollout animations (GIF), multi-panel
spatial trajectory diagnostic plots, and telemetry metrics from the
decentralized closed-loop potential-field baseline controller across
procedural arena layouts (Levels 1 to 5).
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from src.body.design import BodyDesign
from src.env.wrappers import make_couch_env
from src.baselines.heuristic_baseline import DecentralizedPotentialFieldPolicy


LEVEL_NAMES = {
    1: "Level 1: Open Floor (Flat Arena)",
    2: "Level 2: Obstacle Wall (Partition Bypass)",
    3: "Level 3: Narrow Corridor (Channel Navigation)",
    4: "Level 4: Narrow Gate (Constricted Doorway)",
    5: "Level 5: L-Corner (Orthogonal Turn)",
}


def add_hud_overlay(
    img: Image.Image,
    step: int,
    max_steps: int,
    dist: float,
    speed: float,
    level: int,
    n_agents: int,
) -> Image.Image:
    """Renders a clean HUD overlay badge on top of a simulation frame."""
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size

    # Badge background (semi-transparent dark card)
    badge_w, badge_h = int(w * 0.48), int(h * 0.16)
    badge_x, badge_y = 12, 12
    draw.rounded_rectangle(
        [(badge_x, badge_y), (badge_x + badge_w, badge_y + badge_h)],
        radius=8,
        fill=(15, 23, 42, 215),  # Slate 900
        outline=(51, 65, 85, 240),
        width=1,
    )

    # Texts
    line1 = f"Carry the Couch | Lvl {level} ({n_agents} Agents)"
    line2 = f"Step: {step:3d} / {max_steps} | Goal Dist: {dist:.2f} m"
    line3 = f"Speed: {speed:.2f} m/s | Heuristic Baseline"

    draw.text((badge_x + 10, badge_y + 8), line1, fill=(248, 250, 252, 255))
    draw.text((badge_x + 10, badge_y + 26), line2, fill=(56, 189, 248, 255))  # Sky 400
    draw.text((badge_x + 10, badge_y + 44), line3, fill=(148, 163, 184, 255)) # Slate 400

    return img


def draw_oriented_box(
    ax: plt.Axes,
    center: Tuple[float, float],
    length_x: float,
    width_y: float,
    rot_rad: float,
    facecolor: str = "tan",
    edgecolor: str = "saddlebrown",
    alpha: float = 0.8,
    linewidth: float = 1.5,
    label: Optional[str] = None,
) -> None:
    """Draws an oriented rectangle centered at (x, y) with rotation rot_rad."""
    cx, cy = center
    hw, hh = length_x / 2.0, width_y / 2.0

    # Corners in local body frame
    corners_local = np.array([
        [-hw, -hh],
        [hw, -hh],
        [hw, hh],
        [-hw, hh],
    ])

    # Rotation matrix
    c, s = math.cos(rot_rad), math.sin(rot_rad)
    rot_mat = np.array([[c, -s], [s, c]])

    # Transformed corners in world frame
    corners_world = corners_local @ rot_mat.T + np.array([cx, cy])

    polygon = patches.Polygon(
        corners_world,
        closed=True,
        facecolor=facecolor,
        edgecolor=edgecolor,
        alpha=alpha,
        linewidth=linewidth,
        label=label,
        zorder=3,
    )
    ax.add_patch(polygon)

    # Orientation heading indicator
    heading_len = max(hw, hh) * 0.7
    hx = cx + heading_len * c
    hy = cy + heading_len * s
    ax.annotate(
        "",
        xy=(hx, hy),
        xytext=(cx, cy),
        arrowprops=dict(arrowstyle="->", color=edgecolor, lw=1.5),
        zorder=4,
    )


def generate_trajectory_plot(
    history: Dict[str, Any],
    obstacles: List[Dict[str, Any]],
    output_path: Path,
    level: int,
    n_agents: int,
) -> None:
    """Generates a 3-panel publication-grade diagnostic plot of the rollout."""
    fig = plt.figure(figsize=(15, 5), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.0, 1.0])

    couch_traj = np.array(history["couch_pos"])
    agent_trajs = [np.array(t) for t in history["agent_positions"]]
    goal_pos = history["goal_pos"]
    goal_rot = history["goal_rot"]
    dists = np.array(history["goal_distances"])
    speeds = np.array(history["couch_speeds"])
    omegas = np.array(history["couch_omegas"])
    steps = np.arange(len(dists))

    # --- Subplot 1: Overhead 2D Arena Trajectory ---
    ax1 = fig.add_subplot(gs[0])
    arena_lim = 3.2
    ax1.set_xlim(-arena_lim, arena_lim)
    ax1.set_ylim(-arena_lim, arena_lim)
    ax1.set_aspect("equal", adjustable="box")
    ax1.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1")
    ax1.set_facecolor("#f8fafc")

    # Arena boundaries
    arena_rect = patches.Rectangle(
        (-3.0, -3.0), 6.0, 6.0,
        fill=False, edgecolor="#64748b", linewidth=1.5, linestyle="-"
    )
    ax1.add_patch(arena_rect)

    # Obstacles
    for obs in obstacles:
        ox, oy = obs.get("x", 0.0), obs.get("y", 0.0)
        ol = obs.get("length", 0.2)
        ow = obs.get("width", 0.2)
        orot = obs.get("rot", 0.0)
        draw_oriented_box(
            ax1, (ox, oy), ol, ow, orot,
            facecolor="#475569", edgecolor="#1e293b", alpha=0.9, linewidth=1.2,
            label="Obstacle Wall" if obs == obstacles[0] else None
        )

    # Target Goal Zone
    goal_circle = patches.Circle(
        (goal_pos[0], goal_pos[1]),
        radius=0.35,
        facecolor="#bbf7d0",
        edgecolor="#16a34a",
        alpha=0.6,
        linewidth=2.0,
        linestyle="--",
        label="Goal Beacon",
        zorder=2,
    )
    ax1.add_patch(goal_circle)
    # Goal heading arrow
    ghx = goal_pos[0] + 0.30 * math.cos(goal_rot)
    ghy = goal_pos[1] + 0.30 * math.sin(goal_rot)
    ax1.annotate(
        "",
        xy=(ghx, ghy),
        xytext=(goal_pos[0], goal_pos[1]),
        arrowprops=dict(arrowstyle="-|>", color="#15803d", lw=2.2),
        zorder=5,
    )

    # Starting Couch Pose (transparent)
    draw_oriented_box(
        ax1,
        (couch_traj[0, 0], couch_traj[0, 1]),
        history["couch_length"],
        history["couch_width"],
        history["couch_rot"][0],
        facecolor="#fed7aa",
        edgecolor="#c2410c",
        alpha=0.45,
        linewidth=1.2,
        label="Couch Start",
    )

    # Final Couch Pose (solid)
    draw_oriented_box(
        ax1,
        (couch_traj[-1, 0], couch_traj[-1, 1]),
        history["couch_length"],
        history["couch_width"],
        history["couch_rot"][-1],
        facecolor="#f97316",
        edgecolor="#9a3412",
        alpha=0.90,
        linewidth=1.8,
        label="Couch Final",
    )

    # Couch Center of Mass Trajectory Path
    ax1.plot(
        couch_traj[:, 0],
        couch_traj[:, 1],
        color="#c2410c",
        linestyle="-",
        linewidth=2.5,
        label="Couch Path",
        zorder=4,
    )

    # Agent Trajectories
    agent_palette = ["#0284c7", "#7c3aed", "#059669", "#d97706", "#dc2626", "#4f46e5"]
    for i, a_path in enumerate(agent_trajs):
        col = agent_palette[i % len(agent_palette)]
        ax1.plot(
            a_path[:, 0],
            a_path[:, 1],
            color=col,
            linestyle=":",
            linewidth=1.4,
            alpha=0.85,
            label=f"Agent {i+1} Trace",
            zorder=3,
        )
        # Agent start & end points
        ax1.scatter(a_path[0, 0], a_path[0, 1], color=col, s=25, alpha=0.5, zorder=4)
        ax1.scatter(a_path[-1, 0], a_path[-1, 1], color=col, s=50, marker="o", edgecolors="#0f172a", linewidth=1.2, zorder=5)

    ax1.set_title(f"{LEVEL_NAMES.get(level, f'Level {level}')}\nOverhead Multi-Agent Trajectory", fontsize=11, fontweight="bold", pad=8)
    ax1.set_xlabel("X Position (m)", fontsize=9)
    ax1.set_ylabel("Y Position (m)", fontsize=9)
    ax1.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

    # --- Subplot 2: Goal Distance & Progress ---
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("#f8fafc")
    ax2.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1")
    ax2.plot(steps, dists, color="#0284c7", linewidth=2.0, label="Distance to Goal")
    ax2.axhline(0.20, color="#16a34a", linestyle="--", linewidth=1.2, label="Success Tol (0.2 m)")
    
    # Annotate start and final
    ax2.scatter([0, steps[-1]], [dists[0], dists[-1]], color="#0369a1", s=35, zorder=4)
    ax2.annotate(
        f"Start: {dists[0]:.2f} m",
        xy=(0, dists[0]),
        xytext=(steps[-1] * 0.08, dists[0] + 0.05),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color="#0369a1", lw=1.0),
    )
    progress = dists[0] - dists[-1]
    ax2.annotate(
        f"Final: {dists[-1]:.2f} m\n(Closed: {progress:.2f} m)",
        xy=(steps[-1], dists[-1]),
        xytext=(steps[-1] * 0.55, dists[-1] + 0.12),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color="#0369a1", lw=1.0),
    )

    ax2.set_title("Couch Distance to Goal Beacon", fontsize=11, fontweight="bold", pad=8)
    ax2.set_xlabel("Simulation Step", fontsize=9)
    ax2.set_ylabel("Euclidean Distance (m)", fontsize=9)
    ax2.set_ylim(bottom=0.0, top=max(dists.max() * 1.15, 1.0))
    ax2.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # --- Subplot 3: Velocity & Dynamics Profile ---
    ax3 = fig.add_subplot(gs[2])
    ax3.set_facecolor("#f8fafc")
    ax3.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1")

    ax3.plot(steps, speeds, color="#d97706", linewidth=1.8, label="Linear Speed (m/s)")
    ax3.plot(steps, np.abs(omegas), color="#7c3aed", linewidth=1.4, linestyle="--", label="|Angular Vel| (rad/s)")
    
    avg_speed = np.mean(speeds)
    ax3.axhline(avg_speed, color="#b45309", linestyle=":", linewidth=1.2, label=f"Mean Speed ({avg_speed:.2f} m/s)")

    ax3.set_title("Couch Velocity Dynamics Profile", fontsize=11, fontweight="bold", pad=8)
    ax3.set_xlabel("Simulation Step", fontsize=9)
    ax3.set_ylabel("Speed & Rotation Magnitude", fontsize=9)
    ax3.set_ylim(bottom=0.0)
    ax3.legend(loc="upper right", fontsize=8, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_demo(
    level: int = 1,
    n_agents: int = 3,
    max_steps: int = 200,
    seed: int = 42,
    fps: int = 15,
    frame_skip: int = 2,
    resolution: int = 500,
    output_dir: str = "artifacts",
    generate_gif: bool = True,
    generate_plot: bool = True,
    save_json: bool = True,
    show_hud: bool = True,
) -> Dict[str, Any]:
    """Executes a single demo rollout with rendering and analysis."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n==================================================================")
    print(f"  CARRY THE COUCH: BASELINE SHOWCASE DEMO RUNNER")
    print(f"==================================================================")
    print(f"  Layout Level : {level} ({LEVEL_NAMES.get(level, 'Unknown')})")
    print(f"  Agent Swarm  : {n_agents} identical creatures")
    print(f"  Max Steps    : {max_steps} | Seed: {seed}")
    print(f"  Output Dir   : {out_dir.resolve()}")
    print(f"==================================================================\n")

    # Set deterministic seeds
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Instantiate vectorized environment (num_envs=1 for crisp single-episode visualization)
    env = make_couch_env(
        num_envs=1,
        n_agents=n_agents,
        layout_level=level,
        seed=seed,
        max_steps=max_steps,
    )
    policy = DecentralizedPotentialFieldPolicy()

    obs = env.reset()

    # Retrieve initial metadata
    couch = env.scenario.couch
    goal = env.scenario.goal
    couch_len = getattr(couch, "length", 1.4)
    couch_wid = getattr(couch, "width", 0.6)

    goal_pos = goal.state.pos[0].cpu().numpy().tolist()
    goal_rot = goal.state.rot[0].item() if hasattr(goal.state, "rot") else 0.0

    obstacles = env.scenario.layout.get_obstacles()

    # Rollout history logs
    history: Dict[str, Any] = {
        "couch_pos": [],
        "couch_rot": [],
        "couch_speeds": [],
        "couch_omegas": [],
        "agent_positions": [[] for _ in range(n_agents)],
        "goal_distances": [],
        "goal_pos": goal_pos,
        "goal_rot": goal_rot,
        "couch_length": couch_len,
        "couch_width": couch_wid,
    }

    frames: List[Image.Image] = []
    wall_contact_occurred = False
    success_step = -1

    print(f"[*] Starting rollout execution across {max_steps} steps...")

    for step in range(max_steps):
        # 1. Capture visual frame if GIF requested
        if generate_gif and (step % frame_skip == 0):
            raw_frame = env.render(mode="rgb_array")
            img = Image.fromarray(raw_frame)
            if resolution and (img.size != (resolution, resolution)):
                img = img.resize((resolution, resolution), Image.Resampling.BILINEAR)

            current_dist = torch.linalg.vector_norm(couch.state.pos - goal.state.pos, dim=-1).item()
            current_spd = torch.linalg.vector_norm(couch.state.vel, dim=-1).item()

            if show_hud:
                img = add_hud_overlay(
                    img,
                    step=step + 1,
                    max_steps=max_steps,
                    dist=current_dist,
                    speed=current_spd,
                    level=level,
                    n_agents=n_agents,
                )
            frames.append(img)

        # 2. Record telemetry
        c_pos = couch.state.pos[0].cpu().numpy().tolist()
        c_rot = couch.state.rot[0].item()
        c_vel = couch.state.vel[0].cpu().numpy()
        c_omega = couch.state.ang_vel[0].item()
        c_speed = float(np.linalg.norm(c_vel))
        dist_to_goal = torch.linalg.vector_norm(couch.state.pos - goal.state.pos, dim=-1).item()

        history["couch_pos"].append(c_pos)
        history["couch_rot"].append(c_rot)
        history["couch_speeds"].append(c_speed)
        history["couch_omegas"].append(c_omega)
        history["goal_distances"].append(dist_to_goal)

        for i, agent in enumerate(env.agents):
            a_pos = agent.state.pos[0].cpu().numpy().tolist()
            history["agent_positions"][i].append(a_pos)

        # 3. Policy action step
        actions = policy.act_team(obs)
        obs, rewards, dones, infos = env.step(actions)

        # Check success condition
        if "success" in infos[0] and infos[0]["success"][0].item() and success_step < 0:
            success_step = step

        if "couch_wall_contact" in infos[0] and infos[0]["couch_wall_contact"][0].item():
            wall_contact_occurred = True

        if dones[0].item():
            print(f"[!] Episode terminated early at step {step + 1}.")
            break

    # Final summary statistics
    init_dist = history["goal_distances"][0]
    final_dist = history["goal_distances"][-1]
    net_progress = init_dist - final_dist
    pct_progress = (net_progress / max(init_dist, 1e-4)) * 100.0
    mean_speed = float(np.mean(history["couch_speeds"]))
    max_speed = float(np.max(history["couch_speeds"]))

    metrics = {
        "level": level,
        "level_name": LEVEL_NAMES.get(level, f"Level {level}"),
        "n_agents": n_agents,
        "seed": seed,
        "steps_run": len(history["goal_distances"]),
        "max_steps": max_steps,
        "initial_distance_m": float(init_dist),
        "final_distance_m": float(final_dist),
        "net_progress_m": float(net_progress),
        "progress_percentage": float(pct_progress),
        "mean_couch_speed_mps": float(mean_speed),
        "max_couch_speed_mps": float(max_speed),
        "wall_contact_occurred": bool(wall_contact_occurred),
        "reached_goal": bool(success_step >= 0),
        "success_step": int(success_step),
        "final_couch_pos": history["couch_pos"][-1],
        "final_couch_rot": history["couch_rot"][-1],
        "goal_pos": goal_pos,
        "goal_rot": goal_rot,
    }

    # Base file tag
    file_tag = f"demo_baseline_level{level}_{n_agents}agents"

    # Save Animated GIF
    gif_path = out_dir / f"{file_tag}.gif"
    if generate_gif and len(frames) > 0:
        duration_ms = int(1000 / fps)
        print(f"[*] Exporting animated GIF with {len(frames)} frames to {gif_path}...")
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
        metrics["gif_path"] = str(gif_path)
        gif_size_kb = gif_path.stat().st_size / 1024.0
        metrics["gif_size_kb"] = gif_size_kb
        print(f"    -> Saved GIF: {gif_size_kb:.1f} KB")

    # Save Publication Diagnostic Plot
    plot_path = out_dir / f"{file_tag}_trajectory.png"
    if generate_plot:
        print(f"[*] Generating 3-panel publication trajectory diagnostic to {plot_path}...")
        generate_trajectory_plot(
            history=history,
            obstacles=obstacles,
            output_path=plot_path,
            level=level,
            n_agents=n_agents,
        )
        metrics["plot_path"] = str(plot_path)
        plot_size_kb = plot_path.stat().st_size / 1024.0
        metrics["plot_size_kb"] = plot_size_kb
        print(f"    -> Saved Diagnostic Plot: {plot_size_kb:.1f} KB")

    # Save Telemetry JSON
    json_path = out_dir / f"{file_tag}_metrics.json"
    if save_json:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        metrics["metrics_json_path"] = str(json_path)
        print(f"[*] Saved Telemetry Metrics: {json_path}")

    # Print summary card
    print(f"\n------------------------------------------------------------------")
    print(f"  DEMO EXECUTION SUMMARY: {LEVEL_NAMES.get(level, f'Level {level}')}")
    print(f"------------------------------------------------------------------")
    print(f"  Steps Executed   : {metrics['steps_run']} / {max_steps}")
    print(f"  Initial Distance : {init_dist:.3f} m")
    print(f"  Final Distance   : {final_dist:.3f} m")
    print(f"  Net Progress     : {net_progress:+.3f} m ({pct_progress:.1f}%)")
    print(f"  Mean Couch Speed : {mean_speed:.3f} m/s (Max: {max_speed:.3f} m/s)")
    print(f"  Wall Collision   : {'YES' if wall_contact_occurred else 'None'}")
    print(f"  Goal Beacon Zone : {'REACHED at step ' + str(success_step) if success_step >= 0 else 'In Progress'}")
    print(f"------------------------------------------------------------------\n")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Carry the Couch: Baseline Showcase Demo Generator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--level", type=int, default=1, choices=[1, 2, 3, 4, 5], help="Arena layout level (1-5)")
    parser.add_argument("--agents", type=int, default=3, help="Swarm team size N (2-6)")
    parser.add_argument("--steps", type=int, default=200, help="Maximum rollout steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--fps", type=int, default=15, help="Playback frame rate for GIF")
    parser.add_argument("--frame-skip", type=int, default=2, help="Frame downsampling stride")
    parser.add_argument("--resolution", type=int, default=500, help="Square pixel resolution for rendered frames")
    parser.add_argument("--output-dir", type=str, default="artifacts", help="Directory where artifacts will be saved")
    parser.add_argument("--no-gif", action="store_true", help="Disable GIF animation generation")
    parser.add_argument("--no-plot", action="store_true", help="Disable trajectory plotting")
    parser.add_argument("--no-hud", action="store_true", help="Disable HUD overlay badge on GIF")
    parser.add_argument("--no-json", action="store_true", help="Disable telemetry metrics JSON dump")
    parser.add_argument("--all-levels", action="store_true", help="Execute showcase rollouts across all Levels 1-5")

    args = parser.parse_args()

    if args.all_levels:
        summary_results = []
        for lvl in [1, 2, 3, 4, 5]:
            res = run_demo(
                level=lvl,
                n_agents=args.agents,
                max_steps=args.steps,
                seed=args.seed,
                fps=args.fps,
                frame_skip=args.frame_skip,
                resolution=args.resolution,
                output_dir=args.output_dir,
                generate_gif=not args.no_gif,
                generate_plot=not args.no_plot,
                save_json=not args.no_json,
                show_hud=not args.no_hud,
            )
            summary_results.append(res)
        print("\nAll levels completed successfully.")
    else:
        run_demo(
            level=args.level,
            n_agents=args.agents,
            max_steps=args.steps,
            seed=args.seed,
            fps=args.fps,
            frame_skip=args.frame_skip,
            resolution=args.resolution,
            output_dir=args.output_dir,
            generate_gif=not args.no_gif,
            generate_plot=not args.no_plot,
            save_json=not args.no_json,
            show_hud=not args.no_hud,
        )


if __name__ == "__main__":
    main()
