"""Shared evaluation for the couch-mass calibration and the baseline matrix.

One rollout of 800 steps scores BOTH tolerance sets, because no controller observes the tolerance or the time
limit (the env ends an episode only at official success, which implies training-tolerance success).
Safe spawn and the L1 goal-distance fix are on by default (no overlapping starts; couch >= ~1.1 m from goal):
  - official: inside 0.2 m / 0.15 rad at some step <= 500   (same as compare_same_test.py "official")
  - training: inside 0.3 m / 0.3 rad at some step <= 800    (same as compare_same_test.py "train")
It also records how far the couch moved (to test "one agent cannot move it") and the official-tolerance failure
type of every failed episode (same categories as the failure breakdown).
"""
import math

import torch

from _common import PROJECT_ROOT  # noqa: F401  (puts the project root on sys.path)
from src.env.wrappers import make_couch_env, resolve_max_steps

OFFICIAL = (0.2, 0.15, 500)
TRAIN = (0.3, 0.3, 800)
FAIL_TYPES = ("far away at time-out", "close (<0.5 m) but never inside position tolerance",
              "in position, angle never good enough", "reached position, then drifted out (overshoot)",
              "stuck on a wall")


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


@torch.no_grad()
def rollout(act_fn, level, n_agents, seed, num_envs, couch_mass, safe_spawn=True, fix_goal_distance=True,
            corridor_inset=False, env_extra=None):
    """env_extra: other scenario settings, e.g. solid_walls / max_steps_by_level (v16). With max_steps_by_level the
    official and training step limits of that layout are both raised (resolve_max_steps)."""
    po, ro, so = OFFICIAL
    pt, rt, st = TRAIN
    env_extra = dict(env_extra or {})
    by_level = env_extra.pop("max_steps_by_level", None)
    so, st = resolve_max_steps(so, level, by_level), resolve_max_steps(st, level, by_level)
    env = make_couch_env(num_envs=num_envs, n_agents=n_agents, layout_level=level, seed=seed, max_steps=st,
                         obs_mode="structured", success_pos_tol=po, success_rot_tol=ro, couch_mass=couch_mass,
                         shape_aware_spawn=True, safe_spawn=safe_spawn,
                         fix_goal_distance=fix_goal_distance, corridor_inset=corridor_inset,
                         **{**env_extra, **getattr(act_fn, "env_kwargs", {})})   # + lidar settings of a v15+ policy
    if hasattr(act_fn, "reset"):
        act_fn.reset()
    sc = env.scenario
    obs = env.reset()
    start = sc.couch.state.pos.clone()
    B = num_envs
    done = torch.zeros(B, dtype=torch.bool)
    off = torch.zeros(B, dtype=torch.bool)
    trn = torch.zeros(B, dtype=torch.bool)
    max_disp = torch.zeros(B)
    entered = torch.zeros(B, dtype=torch.bool)       # inside the official position tolerance at some step <= 500
    wall_steps = torch.zeros(B)
    d500 = torch.zeros(B)
    r500 = torch.zeros(B)
    for t in range(st):
        obs, _, dones, infos = env.step(act_fn(obs, env))
        i = infos[0]
        live = ~done
        dist, rot = i["dist_to_goal"], i["rot_err_to_goal"].abs()
        disp = torch.linalg.vector_norm(sc.couch.state.pos - start, dim=-1)
        max_disp = torch.where(live, torch.maximum(max_disp, disp), max_disp)
        trn |= live & (dist <= pt) & (rot <= rt)
        if t < so:
            off |= live & i["success"]
            entered |= live & (dist <= po)
            wall_steps += (live & i["couch_wall_contact"].reshape(-1)).float()
            d500 = torch.where(live, dist, d500)
            r500 = torch.where(live, rot, r500)
        done |= dones
        if done.all():
            break
    # official failure type (state at step 500)
    cats = []
    for k in range(B):
        if off[k]:
            cats.append(None)
        elif wall_steps[k] / so > 0.10:
            cats.append(FAIL_TYPES[4])
        elif not entered[k]:
            cats.append(FAIL_TYPES[0] if d500[k] > 0.5 else FAIL_TYPES[1])
        elif d500[k] > po:
            cats.append(FAIL_TYPES[3])
        else:
            cats.append(FAIL_TYPES[2])
    return dict(official=off, train=trn, max_disp=max_disp, final_rot_deg=torch.rad2deg(r500), fail=cats)


def summarize(parts):
    """parts: list of rollout() results (one per seed) -> JSON-able summary."""
    out = {}
    for tol in ("train", "official"):
        s = torch.cat([p[tol] for p in parts])
        k, n = int(s.sum()), len(s)
        lo, hi = wilson(k, n)
        out[tol] = {"success": k / n, "ci95": [lo, hi], "episodes": n,
                    "per_seed": [p[tol].float().mean().item() for p in parts]}
    disp = torch.cat([p["max_disp"] for p in parts])
    out["couch_moved_over_0.5m"] = (disp > 0.5).float().mean().item()
    out["median_max_couch_displacement_m"] = disp.median().item()
    out["mean_final_rot_err_deg_official"] = torch.cat([p["final_rot_deg"] for p in parts]).mean().item()
    fails = [c for p in parts for c in p["fail"] if c is not None]
    out["official_failures"] = {c: fails.count(c) for c in FAIL_TYPES if fails.count(c)}
    return out
