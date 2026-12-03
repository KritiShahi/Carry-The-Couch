#!/usr/bin/env python3
"""Record v16 replay episodes for the 3D demo page.

For one layout and each team size, runs 100 test episodes (checkpoint s0, test seed 777, 20 kg couch, solid walls,
L3 corridor inset, official tolerances 0.2 m / 0.15 rad, 500 steps or 1,000 on L2 / L5) and keeps two of them:
  - success: the successful episode with the median finishing step (a typical success, not the luckiest)
  - failure: the failed episode with the median final distance to the goal (None if all 100 succeeded)
Poses are stored every 2nd physics step (10 frames per simulated second), rounded to 1 mm / 0.001 rad.

    .venv/bin/python scripts/demo3d/record_episodes.py LEVEL   -> artifacts/demo3d/episodes_L<level>.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import torch  # noqa: E402
from src.env.wrappers import LONG_ROUTE_MAX_STEPS, make_couch_env, resolve_max_steps  # noqa: E402
from src.training.evaluate import policy_act_fn  # noqa: E402
from src.training.train import load_policy  # noqa: E402

SIZES = (2, 3, 4, 5, 6, 8, 10, 12)
B, SEED, EVERY = 100, 777, 2
torch.set_num_threads(1)


def r3(t):
    return [round(float(v), 3) for v in t]


@torch.no_grad()
def record(act, level, n):
    T = resolve_max_steps(500, level, LONG_ROUTE_MAX_STEPS)
    env = make_couch_env(num_envs=B, n_agents=n, layout_level=level, seed=SEED, max_steps=T, obs_mode="structured",
                         success_pos_tol=0.2, success_rot_tol=0.15, couch_mass=20.0, shape_aware_spawn=True,
                         safe_spawn=True, fix_goal_distance=True, corridor_inset=True, solid_walls=True,
                         **act.env_kwargs)
    sc = env.scenario
    obs = env.reset()

    def pose():
        c = torch.cat([sc.couch.state.pos, sc.couch.state.rot.reshape(-1, 1)], -1)                  # [B, 3]
        a = torch.stack([torch.cat([ag.state.pos, ag.state.rot.reshape(-1, 1)], -1) for ag in sc.world.agents], 1)
        return torch.cat([c, a.reshape(B, -1)], -1)                                                     # [B, 3 + 3n]

    frames = [pose()]
    done = torch.zeros(B, dtype=torch.bool)
    succ = torch.zeros(B, dtype=torch.bool)
    end = torch.full((B,), T)
    dist = torch.zeros(B)
    for t in range(T):
        obs, _, dones, infos = env.step(act(obs, env))
        i = infos[0]
        live = ~done
        succ |= live & i["success"]
        dist = torch.where(live, i["dist_to_goal"], dist)
        newly = live & dones
        end = torch.where(newly, torch.full_like(end, t + 1), end)
        done |= dones
        frames.append(pose())
        if done.all():
            break
    F = torch.stack(frames, 1)                                                                          # [B, T+1, 3+3n]

    def pack(k):
        k = int(k)
        f = F[k, : int(end[k]) + 1 : EVERY]
        return {"steps": int(end[k]), "success": bool(succ[k]), "final_dist": round(float(dist[k]), 3),
                "frames": [r3(row) for row in f]}

    out = {"n": n, "max_steps": T, "success_rate_100": succ.float().mean().item(),
           "goal": r3(sc.goal.state.pos[0]) + [round(float(sc.target_rot.reshape(-1)[0]), 3)],
           "success": None, "failure": None}
    goals = torch.cat([sc.goal.state.pos, sc.target_rot.reshape(-1, 1)], -1)
    if succ.any():
        idx = succ.nonzero().flatten()
        k = idx[end[idx].float().argsort()[len(idx) // 2]]
        out["success"] = pack(k) | {"goal": r3(goals[k])}
    if (~succ).any():
        idx = (~succ).nonzero().flatten()
        k = idx[dist[idx].argsort()[len(idx) // 2]]
        out["failure"] = pack(k) | {"goal": r3(goals[k])}
    walls = [list(map(float, w)) for w in sc._wall_boxes()]
    lc = sc.layout_config
    geom = {"arena": [lc.arena_width, lc.arena_length], "couch": [lc.couch_length, lc.couch_width],
            "agent_radius": float(sc.world.agents[0].shape.radius), "walls": walls}
    return out, geom


def main():
    level = int(sys.argv[1])
    act = policy_act_fn(load_policy(str(ROOT / "checkpoints/mappo_mix_v16_s0/latest.pt")))
    res = {"level": level, "sizes": {}}
    for n in SIZES:
        if hasattr(act, "reset"):
            act.reset()
        ep, geom = record(act, level, n)
        res["sizes"][str(n)] = ep
        res["geometry"] = geom
        s, f = ep["success"], ep["failure"]
        print(f"L{level} N{n:2d}: {ep['success_rate_100']:.0%} of 100 | success ep {s and s['steps']} steps"
              f" | failure ep {f and (f['steps'], f['final_dist'])}", flush=True)
    out = ROOT / "artifacts/demo3d"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"episodes_L{level}.json").write_text(json.dumps(res, separators=(",", ":")))


if __name__ == "__main__":
    main()
