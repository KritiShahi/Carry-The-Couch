#!/usr/bin/env python3
"""Carry the Couch Together: Physics Test Visual Showcase Runner.

Generates high-resolution overhead animated GIFs, 3-panel publication trajectory
diagnostic figures, and telemetry JSON files for the physical verification tests:
  - Test 2: Pure Dual Translation
  - Test 3: Pure Distal Rotation (Opposed Force Couple)
  - Test 6: Coupled Differential Thrust & Rotation
  - Test 7: ActionTracker 6-Category Multi-Maneuver Showcase
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image, ImageDraw
import torch

from src.body.design import BodyDesign
from src.env.layouts import LayoutConfig
from src.env.wrappers import make_couch_env


def add_test_hud(
    img: Image.Image,
    title: str,
    step: int,
    total_steps: int,
    disp_x: float,
    disp_y: float,
    rot_rad: float,
    active_maneuver: Optional[str] = None,
) -> Image.Image:
    """Renders an informative HUD overlay badge onto the simulation frame."""
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size

    badge_w, badge_h = int(w * 0.54), int(h * 0.18)
    bx, by = 12, 12

    # Slate 900 background with soft border
    draw.rounded_rectangle(
        [(bx, by), (bx + badge_w, by + badge_h)],
        radius=8,
        fill=(15, 23, 42, 220),
        outline=(51, 65, 85, 240),
        width=1,
    )

    line1 = f"Carry the Couch | {title}"
    line2 = f"Step: {step:2d} / {total_steps} | Disp: dx={disp_x:+.3f}m, dy={disp_y:+.3f}m"
    rot_deg = math.degrees(rot_rad)
    line3 = f"Rot: {rot_rad:+.3f} rad ({rot_deg:+.1f} deg)"
    if active_maneuver:
        line3 += f" | {active_maneuver}"

    draw.text((bx + 10, by + 8), line1, fill=(248, 250, 252, 255))
    draw.text((bx + 10, by + 28), line2, fill=(56, 189, 248, 255))  # Sky 400
    draw.text((bx + 10, by + 48), line3, fill=(148, 163, 184, 255)) # Slate 400

    return img


def draw_box(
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
    """Renders an oriented 2D bounding box on a matplotlib axis."""
    cx, cy = center
    hw, hh = length_x / 2.0, width_y / 2.0
    corners_local = np.array([
        [-hw, -hh],
        [hw, -hh],
        [hw, hh],
        [-hw, hh],
    ])
    c, s = math.cos(rot_rad), math.sin(rot_rad)
    rot_mat = np.array([[c, -s], [s, c]])
    corners_world = corners_local @ rot_mat.T + np.array([cx, cy])

    poly = patches.Polygon(
        corners_world,
        closed=True,
        facecolor=facecolor,
        edgecolor=edgecolor,
        alpha=alpha,
        linewidth=linewidth,
        label=label,
        zorder=3,
    )
    ax.add_patch(poly)

    # Heading indicator
    hlen = max(hw, hh) * 0.7
    hx = cx + hlen * c
    hy = cy + hlen * s
    ax.annotate(
        "",
        xy=(hx, hy),
        xytext=(cx, cy),
        arrowprops=dict(arrowstyle="->", color=edgecolor, lw=1.5),
        zorder=4,
    )


def save_test_diagnostic_plot(
    output_path: Path,
    title: str,
    couch_traj: np.ndarray,
    couch_rot: np.ndarray,
    agent_trajs: List[np.ndarray],
    steps: np.ndarray,
    metrics: Dict[str, Any],
) -> None:
    """Generates a 3-panel publication-grade diagnostic figure for the physical test."""
    fig = plt.figure(figsize=(15, 5), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.0, 1.0])

    # 1. Overhead Arena View
    ax1 = fig.add_subplot(gs[0])
    arena_lim = 1.8
    ax1.set_xlim(-arena_lim, arena_lim)
    ax1.set_ylim(-arena_lim, arena_lim)
    ax1.set_aspect("equal", adjustable="box")
    ax1.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1")
    ax1.set_facecolor("#f8fafc")

    # Start couch pose (translucent)
    draw_box(
        ax1,
        (couch_traj[0, 0], couch_traj[0, 1]),
        length_x=1.2,
        width_y=0.6,
        rot_rad=couch_rot[0],
        facecolor="#fed7aa",
        edgecolor="#c2410c",
        alpha=0.45,
        linewidth=1.2,
        label="Couch Start",
    )

    # Final couch pose (solid)
    draw_box(
        ax1,
        (couch_traj[-1, 0], couch_traj[-1, 1]),
        length_x=1.2,
        width_y=0.6,
        rot_rad=couch_rot[-1],
        facecolor="#f97316",
        edgecolor="#9a3412",
        alpha=0.9,
        linewidth=1.8,
        label="Couch Final",
    )

    # Couch CoM trajectory
    ax1.plot(
        couch_traj[:, 0],
        couch_traj[:, 1],
        color="#c2410c",
        linewidth=2.4,
        label="Couch CoM Path",
        zorder=4,
    )

    # Agent traces
    palette = ["#0284c7", "#7c3aed", "#059669"]
    for i, a_path in enumerate(agent_trajs):
        col = palette[i % len(palette)]
        ax1.plot(a_path[:, 0], a_path[:, 1], color=col, linestyle=":", linewidth=1.5, label=f"Agent {i+1} Trace", zorder=3)
        ax1.scatter(a_path[0, 0], a_path[0, 1], color=col, s=25, alpha=0.5, zorder=4)
        ax1.scatter(a_path[-1, 0], a_path[-1, 1], color=col, s=50, marker="o", edgecolors="#0f172a", linewidth=1.2, zorder=5)

    ax1.set_title(f"{title}\nOverhead Motion Trajectory", fontsize=11, fontweight="bold", pad=8)
    ax1.set_xlabel("X Position (m)", fontsize=9)
    ax1.set_ylabel("Y Position (m)", fontsize=9)
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # 2. Linear Displacement Plot
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("#f8fafc")
    ax2.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1")
    dx = couch_traj[:, 0] - couch_traj[0, 0]
    dy = couch_traj[:, 1] - couch_traj[0, 1]
    ax2.plot(steps, dx, color="#0284c7", linewidth=2.0, label="&Delta;X (Forward m)")
    ax2.plot(steps, dy, color="#059669", linewidth=1.6, linestyle="--", label="&Delta;Y (Lateral m)")
    ax2.set_title("Couch Center-of-Mass Displacement", fontsize=11, fontweight="bold", pad=8)
    ax2.set_xlabel("Simulation Step", fontsize=9)
    ax2.set_ylabel("Displacement (m)", fontsize=9)
    ax2.legend(loc="best", fontsize=8, framealpha=0.9)

    # 3. Angular Rotation Plot
    ax3 = fig.add_subplot(gs[2])
    ax3.set_facecolor("#f8fafc")
    ax3.grid(True, linestyle="--", alpha=0.35, color="#cbd5e1")
    dtheta_deg = np.degrees(couch_rot - couch_rot[0])
    ax3.plot(steps, couch_rot, color="#7c3aed", linewidth=2.0, label="&theta; (rad)")
    ax3.plot(steps, dtheta_deg, color="#d97706", linewidth=1.5, linestyle="--", label="&theta; (deg)")
    ax3.set_title("Couch Angular Orientation", fontsize=11, fontweight="bold", pad=8)
    ax3.set_xlabel("Simulation Step", fontsize=9)
    ax3.set_ylabel("Rotation Angle", fontsize=9)
    ax3.legend(loc="best", fontsize=8, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_demo_test2(output_dir: Path, steps: int = 40, resolution: int = 500) -> Dict[str, Any]:
    """Test 2 Demo: Pure Dual Translation."""
    print("\n[*] Executing Demo for Test 2: Pure Dual Translation...")
    body_design = BodyDesign(
        width=0.4,
        length=0.4,
        mass=5.0,
        push_force=30.0,
        grippy_faces=(1.0, 1.0, 1.0, 1.0),
        sensing_range=2.5,
    )
    layout_cfg = LayoutConfig(couch_width=0.6, couch_length=1.2, couch_mass=40.0, floor_friction=0.35)
    env = make_couch_env(num_envs=1, n_agents=2, body_design=body_design, layout_config=layout_cfg)
    env.reset()

    # Center couch, place agents side-by-side along rear face facing +X
    env.scenario.couch.set_pos(torch.tensor([[0.0, 0.0]]), batch_index=None)
    env.scenario.couch.set_rot(torch.tensor([[0.0]]), batch_index=None)
    env.scenario.world.agents[0].set_pos(torch.tensor([[-0.81, 0.15]]), batch_index=None)
    env.scenario.world.agents[0].set_rot(torch.tensor([[0.0]]), batch_index=None)
    env.scenario.world.agents[1].set_pos(torch.tensor([[-0.81, -0.15]]), batch_index=None)
    env.scenario.world.agents[1].set_rot(torch.tensor([[0.0]]), batch_index=None)

    couch_traj = [env.scenario.couch.state.pos[0].cpu().numpy().copy()]
    couch_rot = [env.scenario.couch.state.rot[0].item()]
    agent_trajs = [[a.state.pos[0].cpu().numpy().copy()] for a in env.agents]
    frames: List[Image.Image] = []

    for s in range(steps):
        # Render frame
        raw_frame = env.render(mode="rgb_array")
        img = Image.fromarray(raw_frame)
        if resolution and img.size != (resolution, resolution):
            img = img.resize((resolution, resolution), Image.Resampling.BILINEAR)

        pos_c = env.scenario.couch.state.pos[0].cpu().numpy()
        rot_c = env.scenario.couch.state.rot[0].item()
        img = add_test_hud(img, "Test 2: Dual Translation", s + 1, steps, pos_c[0], pos_c[1], rot_c)
        frames.append(img)

        # Action: Both push full forward +X
        env.step([torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]])])

        couch_traj.append(env.scenario.couch.state.pos[0].cpu().numpy().copy())
        couch_rot.append(env.scenario.couch.state.rot[0].item())
        for i, a in enumerate(env.agents):
            agent_trajs[i].append(a.state.pos[0].cpu().numpy().copy())

    couch_traj = np.array(couch_traj)
    couch_rot = np.array(couch_rot)
    disp_x = float(couch_traj[-1, 0] - couch_traj[0, 0])
    disp_y = float(couch_traj[-1, 1] - couch_traj[0, 1])
    rot_final = float(couch_rot[-1])

    # Save GIF
    gif_path = output_dir / "demo_test2_pure_translation.gif"
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=66, loop=0, optimize=True)

    # Save Diagnostic Plot
    plot_path = output_dir / "demo_test2_pure_translation_trajectory.png"
    save_test_diagnostic_plot(
        plot_path,
        "Test 2: Pure Dual Translation",
        couch_traj,
        couch_rot,
        [np.array(t) for t in agent_trajs],
        np.arange(len(couch_traj)),
        {},
    )

    metrics = {
        "test": "Test 2: Pure Dual Translation",
        "steps": steps,
        "displacement_x_m": disp_x,
        "displacement_y_m": disp_y,
        "rotation_rad": rot_final,
        "rotation_deg": math.degrees(rot_final),
        "gif": str(gif_path.name),
        "plot": str(plot_path.name),
    }
    with open(output_dir / "demo_test2_pure_translation_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"    -> Test 2 Done: dx={disp_x:+.4f}m, dy={disp_y:+.4f}m, rot={rot_final:+.4f} rad")
    return metrics


def run_demo_test3(output_dir: Path, steps: int = 40, resolution: int = 500) -> Dict[str, Any]:
    """Test 3 Demo: Pure Distal Rotation (Opposed Force Couple)."""
    print("\n[*] Executing Demo for Test 3: Pure Distal Rotation...")
    body_design = BodyDesign(
        width=0.4,
        length=0.4,
        mass=5.0,
        push_force=30.0,
        grippy_faces=(1.0, 1.0, 1.0, 1.0),
        sensing_range=2.5,
    )
    layout_cfg = LayoutConfig(couch_width=0.6, couch_length=1.2, couch_mass=40.0, floor_friction=0.35)
    env = make_couch_env(num_envs=1, n_agents=2, body_design=body_design, layout_config=layout_cfg)
    env.reset()

    # Couch at origin, Agent 0 at top-left pushing -Y, Agent 1 at bottom-right pushing +Y
    env.scenario.couch.set_pos(torch.tensor([[0.0, 0.0]]), batch_index=None)
    env.scenario.couch.set_rot(torch.tensor([[0.0]]), batch_index=None)
    env.scenario.world.agents[0].set_pos(torch.tensor([[-0.4, 0.51]]), batch_index=None)
    env.scenario.world.agents[0].set_rot(torch.tensor([[-math.pi / 2.0]]), batch_index=None)
    env.scenario.world.agents[1].set_pos(torch.tensor([[0.4, -0.51]]), batch_index=None)
    env.scenario.world.agents[1].set_rot(torch.tensor([[math.pi / 2.0]]), batch_index=None)

    couch_traj = [env.scenario.couch.state.pos[0].cpu().numpy().copy()]
    couch_rot = [env.scenario.couch.state.rot[0].item()]
    agent_trajs = [[a.state.pos[0].cpu().numpy().copy()] for a in env.agents]
    frames: List[Image.Image] = []

    for s in range(steps):
        raw_frame = env.render(mode="rgb_array")
        img = Image.fromarray(raw_frame)
        if resolution and img.size != (resolution, resolution):
            img = img.resize((resolution, resolution), Image.Resampling.BILINEAR)

        pos_c = env.scenario.couch.state.pos[0].cpu().numpy()
        rot_c = env.scenario.couch.state.rot[0].item()
        img = add_test_hud(img, "Test 3: Distal Rotation", s + 1, steps, pos_c[0], pos_c[1], rot_c)
        frames.append(img)

        # Action: Both apply continuous push force along their respective heading
        env.step([torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]])])

        couch_traj.append(env.scenario.couch.state.pos[0].cpu().numpy().copy())
        couch_rot.append(env.scenario.couch.state.rot[0].item())
        for i, a in enumerate(env.agents):
            agent_trajs[i].append(a.state.pos[0].cpu().numpy().copy())

    couch_traj = np.array(couch_traj)
    couch_rot = np.array(couch_rot)
    disp_x = float(couch_traj[-1, 0] - couch_traj[0, 0])
    disp_y = float(couch_traj[-1, 1] - couch_traj[0, 1])
    rot_final = float(couch_rot[-1])

    gif_path = output_dir / "demo_test3_distal_rotation.gif"
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=66, loop=0, optimize=True)

    plot_path = output_dir / "demo_test3_distal_rotation_trajectory.png"
    save_test_diagnostic_plot(
        plot_path,
        "Test 3: Pure Distal Rotation",
        couch_traj,
        couch_rot,
        [np.array(t) for t in agent_trajs],
        np.arange(len(couch_traj)),
        {},
    )

    metrics = {
        "test": "Test 3: Pure Distal Rotation",
        "steps": steps,
        "displacement_x_m": disp_x,
        "displacement_y_m": disp_y,
        "linear_displacement_m": float(np.linalg.norm([disp_x, disp_y])),
        "rotation_rad": rot_final,
        "rotation_deg": math.degrees(rot_final),
        "gif": str(gif_path.name),
        "plot": str(plot_path.name),
    }
    with open(output_dir / "demo_test3_distal_rotation_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"    -> Test 3 Done: rot={rot_final:+.4f} rad ({math.degrees(rot_final):.1f} deg), linear_disp={metrics['linear_displacement_m']:.4f}m")
    return metrics


def run_demo_test6(output_dir: Path, steps: int = 40, resolution: int = 500) -> Dict[str, Any]:
    """Test 6 Demo: Coupled Differential Thrust & Rotation."""
    print("\n[*] Executing Demo for Test 6: Coupled Differential Thrust & Rotation...")
    body_design = BodyDesign(
        width=0.4,
        length=0.4,
        mass=5.0,
        push_force=30.0,
        grippy_faces=(1.0, 1.0, 1.0, 1.0),
        sensing_range=2.5,
    )
    layout_cfg = LayoutConfig(couch_width=0.6, couch_length=1.2, couch_mass=40.0, floor_friction=0.35)
    env = make_couch_env(num_envs=1, n_agents=2, body_design=body_design, layout_config=layout_cfg)
    env.reset()

    # Agent 0 at rear-left (-0.81, 0.20), Agent 1 at rear-right (-0.81, -0.20)
    env.scenario.couch.set_pos(torch.tensor([[0.0, 0.0]]), batch_index=None)
    env.scenario.couch.set_rot(torch.tensor([[0.0]]), batch_index=None)
    env.scenario.world.agents[0].set_pos(torch.tensor([[-0.81, 0.20]]), batch_index=None)
    env.scenario.world.agents[0].set_rot(torch.tensor([[0.0]]), batch_index=None)
    env.scenario.world.agents[1].set_pos(torch.tensor([[-0.81, -0.20]]), batch_index=None)
    env.scenario.world.agents[1].set_rot(torch.tensor([[0.0]]), batch_index=None)

    couch_traj = [env.scenario.couch.state.pos[0].cpu().numpy().copy()]
    couch_rot = [env.scenario.couch.state.rot[0].item()]
    agent_trajs = [[a.state.pos[0].cpu().numpy().copy()] for a in env.agents]
    frames: List[Image.Image] = []

    action_0 = torch.tensor([[1.0, 0.0]])
    action_1 = torch.tensor([[1.0, 0.5]])

    for s in range(steps):
        raw_frame = env.render(mode="rgb_array")
        img = Image.fromarray(raw_frame)
        if resolution and img.size != (resolution, resolution):
            img = img.resize((resolution, resolution), Image.Resampling.BILINEAR)

        pos_c = env.scenario.couch.state.pos[0].cpu().numpy()
        rot_c = env.scenario.couch.state.rot[0].item()
        img = add_test_hud(img, "Test 6: Coupled Thrust & Rot", s + 1, steps, pos_c[0], pos_c[1], rot_c)
        frames.append(img)

        env.step([action_0, action_1])

        couch_traj.append(env.scenario.couch.state.pos[0].cpu().numpy().copy())
        couch_rot.append(env.scenario.couch.state.rot[0].item())
        for i, a in enumerate(env.agents):
            agent_trajs[i].append(a.state.pos[0].cpu().numpy().copy())

    couch_traj = np.array(couch_traj)
    couch_rot = np.array(couch_rot)
    disp_x = float(couch_traj[-1, 0] - couch_traj[0, 0])
    disp_y = float(couch_traj[-1, 1] - couch_traj[0, 1])
    rot_final = float(couch_rot[-1])

    gif_path = output_dir / "demo_test6_coupled_differential.gif"
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=66, loop=0, optimize=True)

    plot_path = output_dir / "demo_test6_coupled_differential_trajectory.png"
    save_test_diagnostic_plot(
        plot_path,
        "Test 6: Coupled Thrust & Rotation",
        couch_traj,
        couch_rot,
        [np.array(t) for t in agent_trajs],
        np.arange(len(couch_traj)),
        {},
    )

    metrics = {
        "test": "Test 6: Coupled Differential Thrust & Rotation",
        "steps": steps,
        "displacement_x_m": disp_x,
        "displacement_y_m": disp_y,
        "rotation_rad": rot_final,
        "rotation_deg": math.degrees(rot_final),
        "gif": str(gif_path.name),
        "plot": str(plot_path.name),
    }
    with open(output_dir / "demo_test6_coupled_differential_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"    -> Test 6 Done: dx={disp_x:+.4f}m, rot={rot_final:+.4f} rad ({math.degrees(rot_final):.1f} deg)")
    return metrics


def run_demo_test7(output_dir: Path, resolution: int = 500) -> Dict[str, Any]:
    """Test 7 Demo: ActionTracker 6-Category Multi-Maneuver Showcase.
    
    Sequentially executes 4 visual phases demonstrating the physical behaviors
    tracked by ActionTracker:
      Phase 1: Pure Translation (both push forward +X, 12 steps)
      Phase 2: Arc Steering (differential push, 12 steps)
      Phase 3: Opposed Couple (distal in-place spin, 15 steps)
      Phase 4: Repositioning & Back-Off (transit, 12 steps)
    """
    print("\n[*] Executing Demo for Test 7: ActionTracker 6-Category Showcase...")
    body_design = BodyDesign(
        width=0.4,
        length=0.4,
        mass=5.0,
        push_force=30.0,
        grippy_faces=(1.0, 1.0, 1.0, 1.0),
        sensing_range=2.5,
    )
    layout_cfg = LayoutConfig(couch_width=0.6, couch_length=1.2, couch_mass=40.0, floor_friction=0.35)
    env = make_couch_env(num_envs=1, n_agents=2, body_design=body_design, layout_config=layout_cfg)

    frames: List[Image.Image] = []
    couch_traj: List[np.ndarray] = []
    couch_rot: List[float] = []
    agent_trajs: List[List[np.ndarray]] = [[], []]
    maneuver_labels: List[str] = []

    step_global = 0
    total_steps = 12 + 12 + 15 + 12

    # --- Phase 1: Pure Translation (12 steps) ---
    env.reset()
    env.scenario.couch.set_pos(torch.tensor([[0.0, 0.0]]), batch_index=None)
    env.scenario.couch.set_rot(torch.tensor([[0.0]]), batch_index=None)
    env.scenario.world.agents[0].set_pos(torch.tensor([[-0.81, 0.15]]), batch_index=None)
    env.scenario.world.agents[0].set_rot(torch.tensor([[0.0]]), batch_index=None)
    env.scenario.world.agents[1].set_pos(torch.tensor([[-0.81, -0.15]]), batch_index=None)
    env.scenario.world.agents[1].set_rot(torch.tensor([[0.0]]), batch_index=None)

    for _ in range(12):
        step_global += 1
        raw_frame = env.render(mode="rgb_array")
        img = Image.fromarray(raw_frame)
        if resolution and img.size != (resolution, resolution):
            img = img.resize((resolution, resolution), Image.Resampling.BILINEAR)

        pos_c = env.scenario.couch.state.pos[0].cpu().numpy()
        rot_c = env.scenario.couch.state.rot[0].item()
        img = add_test_hud(img, "Test 7: ActionTracker", step_global, total_steps, pos_c[0], pos_c[1], rot_c, "Phase 1: Translation")
        frames.append(img)
        couch_traj.append(pos_c.copy())
        couch_rot.append(rot_c)
        agent_trajs[0].append(env.agents[0].state.pos[0].cpu().numpy().copy())
        agent_trajs[1].append(env.agents[1].state.pos[0].cpu().numpy().copy())
        maneuver_labels.append("Translation")

        env.step([torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]])])

    # --- Phase 2: Arc Steering (12 steps) ---
    for _ in range(12):
        step_global += 1
        raw_frame = env.render(mode="rgb_array")
        img = Image.fromarray(raw_frame)
        if resolution and img.size != (resolution, resolution):
            img = img.resize((resolution, resolution), Image.Resampling.BILINEAR)

        pos_c = env.scenario.couch.state.pos[0].cpu().numpy()
        rot_c = env.scenario.couch.state.rot[0].item()
        img = add_test_hud(img, "Test 7: ActionTracker", step_global, total_steps, pos_c[0], pos_c[1], rot_c, "Phase 2: Arc Steering")
        frames.append(img)
        couch_traj.append(pos_c.copy())
        couch_rot.append(rot_c)
        agent_trajs[0].append(env.agents[0].state.pos[0].cpu().numpy().copy())
        agent_trajs[1].append(env.agents[1].state.pos[0].cpu().numpy().copy())
        maneuver_labels.append("Arc Steering")

        env.step([torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.6]])])

    # --- Phase 3: Opposed Couple (In-Place Spin, 15 steps) ---
    c_cur_pos = env.scenario.couch.state.pos[0].clone()
    c_cur_rot = env.scenario.couch.state.rot[0].clone()
    # Re-dock agents to distal opposite faces
    env.scenario.world.agents[0].set_pos(torch.tensor([[c_cur_pos[0].item() - 0.4, c_cur_pos[1].item() + 0.51]]), batch_index=None)
    env.scenario.world.agents[0].set_rot(torch.tensor([[-math.pi / 2.0]]), batch_index=None)
    env.scenario.world.agents[1].set_pos(torch.tensor([[c_cur_pos[0].item() + 0.4, c_cur_pos[1].item() - 0.51]]), batch_index=None)
    env.scenario.world.agents[1].set_rot(torch.tensor([[math.pi / 2.0]]), batch_index=None)

    for _ in range(15):
        step_global += 1
        raw_frame = env.render(mode="rgb_array")
        img = Image.fromarray(raw_frame)
        if resolution and img.size != (resolution, resolution):
            img = img.resize((resolution, resolution), Image.Resampling.BILINEAR)

        pos_c = env.scenario.couch.state.pos[0].cpu().numpy()
        rot_c = env.scenario.couch.state.rot[0].item()
        img = add_test_hud(img, "Test 7: ActionTracker", step_global, total_steps, pos_c[0], pos_c[1], rot_c, "Phase 3: Opposed Couple")
        frames.append(img)
        couch_traj.append(pos_c.copy())
        couch_rot.append(rot_c)
        agent_trajs[0].append(env.agents[0].state.pos[0].cpu().numpy().copy())
        agent_trajs[1].append(env.agents[1].state.pos[0].cpu().numpy().copy())
        maneuver_labels.append("Opposed Couple")

        env.step([torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]])])

    # --- Phase 4: Repositioning & Back-Off (12 steps) ---
    # Agent 0 backs off away from couch, Agent 1 circles around
    env.scenario.world.agents[0].set_rot(torch.tensor([[math.pi]]), batch_index=None)
    for _ in range(12):
        step_global += 1
        raw_frame = env.render(mode="rgb_array")
        img = Image.fromarray(raw_frame)
        if resolution and img.size != (resolution, resolution):
            img = img.resize((resolution, resolution), Image.Resampling.BILINEAR)

        pos_c = env.scenario.couch.state.pos[0].cpu().numpy()
        rot_c = env.scenario.couch.state.rot[0].item()
        img = add_test_hud(img, "Test 7: ActionTracker", step_global, total_steps, pos_c[0], pos_c[1], rot_c, "Phase 4: Repositioning")
        frames.append(img)
        couch_traj.append(pos_c.copy())
        couch_rot.append(rot_c)
        agent_trajs[0].append(env.agents[0].state.pos[0].cpu().numpy().copy())
        agent_trajs[1].append(env.agents[1].state.pos[0].cpu().numpy().copy())
        maneuver_labels.append("Repositioning")

        env.step([torch.tensor([[1.0, 0.0]]), torch.tensor([[0.5, 0.8]])])

    couch_traj = np.array(couch_traj)
    couch_rot = np.array(couch_rot)

    gif_path = output_dir / "demo_test7_action_tracker.gif"
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=75, loop=0, optimize=True)

    plot_path = output_dir / "demo_test7_action_tracker_trajectory.png"
    save_test_diagnostic_plot(
        plot_path,
        "Test 7: ActionTracker 6-Category Showcase",
        couch_traj,
        couch_rot,
        [np.array(t) for t in agent_trajs],
        np.arange(len(couch_traj)),
        {},
    )

    metrics = {
        "test": "Test 7: ActionTracker 6-Category Showcase",
        "total_steps": step_global,
        "phases_executed": ["Translation", "Arc Steering", "Opposed Couple", "Repositioning & Back-Off"],
        "final_displacement_x_m": float(couch_traj[-1, 0]),
        "final_displacement_y_m": float(couch_traj[-1, 1]),
        "final_rotation_rad": float(couch_rot[-1]),
        "gif": str(gif_path.name),
        "plot": str(plot_path.name),
    }
    with open(output_dir / "demo_test7_action_tracker_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"    -> Test 7 Done: {step_global} steps across 4 maneuver phases.")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Carry the Couch: Physics Test Visual Showcase Runner")
    parser.add_argument("--test", type=str, default="all", choices=["2", "3", "6", "7", "all"], help="Test number to run")
    parser.add_argument("--output-dir", type=str, default="artifacts", help="Output directory")
    parser.add_argument("--resolution", type=int, default=500, help="Square pixel resolution")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("==================================================================")
    print("  PHYSICS VERIFICATION TEST DEMO RUNNER (Tests 2, 3, 6, 7)")
    print("==================================================================")

    results = {}
    if args.test in ["2", "all"]:
        results["test_2"] = run_demo_test2(out_dir, resolution=args.resolution)
    if args.test in ["3", "all"]:
        results["test_3"] = run_demo_test3(out_dir, resolution=args.resolution)
    if args.test in ["6", "all"]:
        results["test_6"] = run_demo_test6(out_dir, resolution=args.resolution)
    if args.test in ["7", "all"]:
        results["test_7"] = run_demo_test7(out_dir, resolution=args.resolution)

    print("\n[+] All requested physics test demos generated successfully!")


if __name__ == "__main__":
    main()
