"""Curriculum MAPPO trainer for Carry the Couch Together (Milestone 2).

Usage:
    python -m src.training.train --config configs/mappo_default.json --run_id my_run --seed 0
    python -m src.training.train --config configs/mappo_smoke.json   # 1-2 minute pipeline check

Outputs:
    runs/<run_id>/config.json      resolved config + seeds + library versions (deterministic re-run)
    runs/<run_id>/metrics.csv      one row per PPO iteration
    runs/<run_id>/eval.csv         periodic deterministic evaluations on validation seeds
    runs/<run_id>/final_eval.json  final evaluation with official tolerances
    checkpoints/<run_id>/latest.pt, best_L<level>.pt
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.shared_policy import OBS_FLAT_DIM, SharedActorCritic  # noqa: E402
from src.training.buffer import concat_batches  # noqa: E402
from src.training.collector import EnvGroup, RewardScaler  # noqa: E402
from src.training.evaluate import policy_act_fn, run_episodes  # noqa: E402
from src.training.mappo import MAPPO, PPOConfig  # noqa: E402
from src.training.state import AGENT_STATE_DIM, GLOBAL_DIM  # noqa: E402


# ------------------------------------------------------------------------------ config
DEFAULT_CONFIG: Dict[str, Any] = {
    "run_name": "mappo",
    "seed": 0,
    "critic_type": "mappo",
    "noise_sigma": 0.05,
    "rollout_steps": 128,
    "envs_per_group": 32,
    "replay_fraction": 0.2,
    "num_threads": 4,
    "model": {"hidden": 128, "phi_dim": 64, "peer_embed_dim": 32, "init_log_std": -0.5, "normalize_obs": True},
    "ppo": PPOConfig().to_dict(),
    "reward_scaling": True,
    # Reward-shaping overrides passed to CouchTransportScenario (training only; env defaults unchanged)
    "env_kwargs": {},
    "eval": {"every": 10, "num_envs": 50},
    "checkpoint_every": 10,
    "phases": [],
    "final_eval": {"pos_tol": 0.2, "rot_tol": 0.15, "max_steps": 500, "team_sizes": [2, 3, 4]},
}


def deep_update(base: Dict, upd: Dict) -> Dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Optional[str], overrides: Optional[Dict] = None) -> Dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path:
        cfg = deep_update(cfg, json.loads(Path(path).read_text()))
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def environment_versions() -> Dict[str, str]:
    import vmas

    info = {"python": platform.python_version(), "torch": torch.__version__, "vmas": vmas.__version__,
            "numpy": np.__version__, "platform": platform.platform()}
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        info["git_commit"] = "unavailable (no commits yet)"
    return info


# ------------------------------------------------------------------------------ helpers
SENSING_KEYS = ("lidar_rays", "lidar_range", "couch_lidar_rays", "couch_lidar_range")


def sensing_kwargs(cfg: Dict) -> Dict:
    """Env settings that change the observation/critic-state width (v15 lidar); {} when lidar is off."""
    ek = cfg.get("env_kwargs", {})
    if int(ek.get("lidar_rays", 0)) <= 0 and int(ek.get("couch_lidar_rays", 0)) <= 0:
        return {}
    return {k: ek[k] for k in SENSING_KEYS if k in ek}


def build_policy(cfg: Dict) -> SharedActorCritic:
    m = cfg["model"]
    sense = sensing_kwargs(cfg)
    mappo = cfg["critic_type"] == "mappo"
    return SharedActorCritic(
        critic_type=cfg["critic_type"],
        global_dim=(GLOBAL_DIM + int(sense.get("couch_lidar_rays", 0))) if mappo else 0,
        agent_state_dim=AGENT_STATE_DIM if mappo else 0,
        hidden=m["hidden"], phi_dim=m["phi_dim"], peer_embed_dim=m["peer_embed_dim"],
        init_log_std=m["init_log_std"], normalize_obs=m["normalize_obs"],
        min_log_std=m.get("min_log_std", -5.0), value_norm=m.get("value_norm", False),
        obs_dim=OBS_FLAT_DIM + int(sense.get("lidar_rays", 0)), sensing=sense or None,
    )


def phase_levels(phase: Dict) -> List[int]:
    """Levels a phase trains on: the keys of level_mix (v15 mixed-layout phase) or just phase['level']."""
    if phase.get("level_mix"):
        return sorted(int(k) for k in phase["level_mix"])
    return [phase["level"]]


def phase_tag(phase: Dict) -> str:
    """Name used for a phase's best checkpoints. Mixed phases over all five layouts keep v15's "mix"; a mix over fewer
    layouts (v16's staged phases) is tagged by its layouts, e.g. "mix13", so a best score on an easier subset can never
    stand in for the best on the full set."""
    if not phase.get("level_mix"):
        return str(phase["level"])
    lv = phase_levels(phase)
    return "mix" if lv == [1, 2, 3, 4, 5] else "mix" + "".join(str(x) for x in lv)


# ------------------------------------------------------------------------------ v16: add sensing to a trained policy
_SENSING_CONFIG_KEYS = ("obs_dim", "global_dim", "sensing")


@torch.no_grad()
def sensing_stats(cfg: Dict, levels=(1, 2, 3, 4, 5), envs_per_level: int = 64) -> Dict[str, torch.Tensor]:
    """Mean / variance of the lidar readings (agent rays, couch rays) over start states of the given layouts, used to
    initialise the new observation-normaliser entries when lidar is added to a trained policy (expand_for_sensing).
    The normaliser's sample count is shared by all inputs and is already ~1e8 for a trained policy, so these entries
    barely move afterwards: starting them from real data matters."""
    from src.env.wrappers import make_couch_env
    from src.training.state import build_step_batch
    ek = dict(cfg.get("env_kwargs", {}))
    agent_rows, couch_rows = [], []
    for i, lv in enumerate(levels):
        env = make_couch_env(num_envs=envs_per_level, n_agents=2, layout_level=lv, seed=90000 + i,
                             noise_sigma=cfg["noise_sigma"], max_steps=500, obs_mode="structured", **ek)
        obs = env.reset()
        for o in obs:
            agent_rows.append(o["obs_flat"][:, OBS_FLAT_DIM:])
        g = build_step_batch(obs, env.scenario)["global_flat"]
        couch_rows.append(g.reshape(-1, g.shape[-1])[:, GLOBAL_DIM:])
    a, c = torch.cat(agent_rows), torch.cat(couch_rows)
    return {"obs_mean": a.mean(0), "obs_var": a.var(0, unbiased=False).clamp(min=1e-2),
            "global_mean": c.mean(0), "global_var": c.var(0, unbiased=False).clamp(min=1e-2)}


def _spread(old: torch.Tensor, segments, new_width: int, dim: int = -1) -> torch.Tensor:
    """Copy slices of `old` into a zero tensor of width new_width along dim. segments: [(old_start, old_end, new_start)]."""
    shape = list(old.shape)
    shape[dim] = new_width
    out = torch.zeros(shape, dtype=old.dtype)
    for a, b, n in segments:
        out.narrow(dim, n, b - a).copy_(old.narrow(dim, a, b - a))
    return out


@torch.no_grad()
def expand_for_sensing(old_sd: Dict[str, torch.Tensor], old_cfg: Dict, policy: SharedActorCritic,
                       stats: Optional[Dict[str, torch.Tensor]] = None) -> None:
    """Load a policy trained WITHOUT lidar (e.g. v13) into `policy`, which has lidar inputs (v15 layout: 16 agent rays
    appended to the 20 local inputs; 16 couch rays appended to the critic's 21 global inputs).

    The weights reading the new inputs are set to 0 and every other weight is copied, so the expanded policy computes
    exactly what the old one did (the first layer of each trunk is Linear -> LayerNorm, and zero columns leave its
    output unchanged) until training starts using the lidar. New normaliser entries start from `stats`.
    """
    new_cfg = policy.config
    diff = {k for k in set(old_cfg) | set(new_cfg) if old_cfg.get(k) != new_cfg.get(k)}
    if not diff <= set(_SENSING_CONFIG_KEYS):
        raise ValueError(f"expand_for_sensing: model configs differ beyond sensing: {sorted(diff - set(_SENSING_CONFIG_KEYS))}")
    o_old, o_new = old_cfg.get("obs_dim", OBS_FLAT_DIM), new_cfg.get("obs_dim", OBS_FLAT_DIM)
    g_old, g_new = old_cfg.get("global_dim", 0), new_cfg.get("global_dim", 0)
    if o_new < o_old or g_new < g_old:
        raise ValueError("expand_for_sensing only adds inputs")
    pe = new_cfg["peer_embed_dim"]
    target = policy.state_dict()
    out = {}
    for k, v in old_sd.items():
        if k not in target:
            raise ValueError(f"expand_for_sensing: unexpected key {k}")
        t = target[k]
        if k in ("obs_rms.mean", "obs_rms.var", "global_rms.mean", "global_rms.var"):
            w_new = o_new if k.startswith("obs") else g_new
            fill = torch.zeros(w_new) if k.endswith("mean") else torch.ones(w_new)
            fill[: v.shape[0]] = v
            if stats is not None and w_new > v.shape[0]:
                key = ("obs_" if k.startswith("obs") else "global_") + k.split(".")[-1]
                fill[v.shape[0]:] = stats[key]
            out[k] = fill
        elif k == "actor_trunk.0.weight":
            out[k] = _spread(v, [(0, o_old, 0), (o_old, o_old + pe, o_new)], t.shape[1])
        elif k == "critic_trunk.0.weight":
            segs = [(0, o_old, 0), (o_old, o_old + pe, o_new)]                       # local obs, peers
            if new_cfg["critic_type"] == "mappo":
                segs += [(o_old + pe, o_old + pe + g_old, o_new + pe),                # global state
                         (o_old + pe + g_old, o_old + pe + g_old + pe, o_new + pe + g_new)]   # team encoder
            out[k] = _spread(v, segs, t.shape[1])
        else:
            if v.shape != t.shape:
                raise ValueError(f"expand_for_sensing: shape mismatch for {k}: {tuple(v.shape)} vs {tuple(t.shape)}")
            out[k] = v
    missing = set(target) - set(out)
    if missing:
        raise ValueError(f"expand_for_sensing: checkpoint lacks {sorted(missing)}")
    policy.load_state_dict(out)


def save_checkpoint(path: Path, policy, algo: MAPPO, scaler, cfg, state: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": policy.state_dict(),
            "model_config": policy.config,
            "optimizer": algo.optimizer.state_dict(),
            "reward_scaler": scaler.state_dict() if scaler else None,
            "config": cfg,
            "train_state": state,
            "policy_sha256": policy.actor_parameters_sha256(),
            "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()},
        },
        path,
    )


def load_policy(path: str) -> SharedActorCritic:
    """Loads a policy (actor + critic + normalizers) from a checkpoint for evaluation."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    policy = SharedActorCritic(**ckpt["model_config"])
    policy.load_state_dict(ckpt["model"])
    policy.eval()
    if policy.actor_parameters_sha256() != ckpt["policy_sha256"]:
        raise ValueError("Checkpoint policy hash mismatch: weights were altered")
    return policy


def make_groups(cfg: Dict, phase: Dict, phase_idx: int, all_levels_so_far: List[int]) -> List[EnvGroup]:
    """One env group per team size on the phase level, plus a replay group on an earlier level."""
    groups = []
    with_global = cfg["critic_type"] == "mappo"
    base_seed = cfg["seed"] * 1000 + phase_idx * 50
    common = dict(noise_sigma=cfg["noise_sigma"], max_steps=phase["max_steps"],
                  pos_tol=phase["pos_tol"], rot_tol=phase["rot_tol"], with_global=with_global,
                  env_kwargs={**cfg.get("env_kwargs", {}), **phase.get("env_kwargs", {})})
    if phase.get("level_mix"):
        # v15: one group per layout, sized by its share of envs_total (per team size); no separate replay group
        # because every layout is already in the batch.
        total = cfg["envs_total"]
        for i, lv in enumerate(phase_levels(phase)):
            share = float(phase["level_mix"][str(lv)])
            for j, n in enumerate(phase["team_sizes"]):
                groups.append(EnvGroup(level=lv, n_agents=n, num_envs=max(int(round(share * total)), 4),
                                       seed=base_seed + 5 * i + j, **common))
        return groups
    n_main = cfg["envs_per_group"]
    for j, n in enumerate(phase["team_sizes"]):
        groups.append(EnvGroup(level=phase["level"], n_agents=n, num_envs=n_main, seed=base_seed + j, **common))
    # "replay_levels" adds practice levels that were learned in an earlier run (warm start), e.g. [1] on L2.
    earlier = sorted({lv for lv in list(all_levels_so_far) + list(cfg.get("replay_levels", []))
                      if lv != phase["level"]})
    if earlier and cfg["replay_fraction"] > 0:
        n_replay = max(int(round(cfg["replay_fraction"] * n_main * len(phase["team_sizes"]))), 4)
        rng = random.Random(base_seed)
        groups.append(EnvGroup(level=rng.choice(earlier), n_agents=rng.choice(phase["team_sizes"]),
                               num_envs=n_replay, seed=base_seed + 40, **common))
    return groups


def evaluate_phase(policy, cfg: Dict, level: int, team_sizes: List[int], pos_tol, rot_tol, max_steps) -> List[Dict]:
    policy.eval()
    rows = []
    for n in team_sizes:
        rows.append(run_episodes(
            policy_act_fn(policy, deterministic=True), level=level, n_agents=n,
            num_envs=cfg["eval"]["num_envs"], max_steps=max_steps, pos_tol=pos_tol, rot_tol=rot_tol,
            noise_sigma=cfg["noise_sigma"], couch_mass=cfg.get("env_kwargs", {}).get("couch_mass"),
            shape_aware_spawn=bool(cfg.get("env_kwargs", {}).get("shape_aware_spawn", False)),
            safe_spawn=bool(cfg.get("env_kwargs", {}).get("safe_spawn", False)),
            fix_goal_distance=bool(cfg.get("env_kwargs", {}).get("fix_goal_distance", False)),
            env_extra={"corridor_inset": bool(cfg.get("env_kwargs", {}).get("corridor_inset", False)),
                       **{k: cfg["env_kwargs"][k] for k in ("solid_walls", "max_steps_by_level")
                          if k in cfg.get("env_kwargs", {})},
                       **sensing_kwargs(cfg)},
        ))
    policy.train()
    return rows


class CSVLogger:
    def __init__(self, path: Path):
        self.path = path
        self.fields: Optional[List[str]] = None

    def log(self, row: Dict[str, Any]) -> None:
        if self.fields is None:
            self.fields = list(row.keys())
            with open(self.path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self.fields).writeheader()
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore").writerow(row)


# ------------------------------------------------------------------------------ main loop
def train(cfg: Dict, run_id: str, out_root: Path = PROJECT_ROOT, verbose: bool = True) -> Dict[str, Any]:
    torch.set_num_threads(cfg.get("num_threads", 4))
    set_global_seeds(cfg["seed"])
    run_dir = out_root / "runs" / run_id
    ckpt_dir = out_root / "checkpoints" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(
        {"run_id": run_id, "config": cfg, "versions": environment_versions(),
         "seed_convention": {"train": "seed*1000 + phase*50 + group", "val": "10000 + 100*level + N",
                             "hidden_test": "20000+ (unused in M2)"}}, indent=2))

    policy = build_policy(cfg)
    ppo_cfg = PPOConfig(**cfg["ppo"])
    scaler = RewardScaler(ppo_cfg.gamma) if cfg["reward_scaling"] else None
    init_ckpt = cfg.get("init_checkpoint")
    if init_ckpt:
        # Warm start: copy the weights (actor, critic, observation normalizers) and the reward scaler's running
        # statistics from an earlier run. "{seed}" in the path is replaced by this run's seed. The optimizer and
        # the learning-rate schedule start fresh.
        init_path = PROJECT_ROOT / init_ckpt.format(seed=cfg["seed"])
        ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
        if cfg.get("init_expand_sensing") and ckpt["model_config"] != policy.config:
            # v16: the checkpoint has no lidar (v13); add lidar inputs with zero weights (starts as the old policy)
            expand_for_sensing(ckpt["model"], ckpt["model_config"], policy, sensing_stats(cfg))
            if verbose:
                print("expanded the checkpoint with zero-weight lidar inputs", flush=True)
        elif ckpt["model_config"] != policy.config:
            raise ValueError(f"init_checkpoint model config differs from this config: {ckpt['model_config']}")
        else:
            policy.load_state_dict(ckpt["model"])
        if scaler is not None and ckpt.get("reward_scaler") is not None:
            scaler.load_state_dict(ckpt["reward_scaler"])
        if verbose:
            print(f"warm start from {init_path}", flush=True)
    algo = MAPPO(policy, ppo_cfg)
    metrics_log = CSVLogger(run_dir / "metrics.csv")
    eval_log = CSVLogger(run_dir / "eval.csv")

    T = cfg["rollout_steps"]
    total_iters = sum(p["max_iterations"] for p in cfg["phases"])
    global_iter, agent_steps = 0, 0
    best_by_level: Dict[int, float] = {}
    phase_results = []
    levels_seen: List[int] = []
    t_start = time.time()

    for p_idx, phase in enumerate(cfg["phases"]):
        p_levels, tag = phase_levels(phase), phase_tag(phase)
        levels_seen.extend(lv for lv in p_levels if lv not in levels_seen)
        groups = make_groups(cfg, phase, p_idx, levels_seen)
        k_pad = max(g.n_agents for g in groups) - 1
        n_pad = max(g.n_agents for g in groups)
        if verbose:
            desc = ", ".join(f"L{g.level}/N{g.n_agents}x{g.num_envs}" for g in groups)
            print(f"\n=== Phase {phase['name']} (level {tag}) groups: {desc}", flush=True)
        advanced = False
        last_eval = None
        for it in range(phase["max_iterations"]):
            t0 = time.time()
            ent_coef = algo.set_progress(1.0 - global_iter / max(total_iters, 1))
            flat_batches, episodes = [], []
            for g in groups:
                buf, last_v, eps = g.collect(policy, T, scaler)
                buf.compute_returns(last_v, ppo_cfg.gamma, ppo_cfg.gae_lambda)
                flat_batches.append(buf.flatten(k_pad, n_pad))
                episodes += eps
                agent_steps += T * g.num_envs * g.n_agents
            data = concat_batches(flat_batches)
            upd = algo.update(data, ent_coef, epochs=phase.get("epochs"))
            global_iter += 1

            main_eps = [e for e in episodes if e["level"] in p_levels]
            row = {
                "iter": global_iter, "phase": phase["name"], "level": tag,
                "agent_steps": agent_steps, "wall_time_s": round(time.time() - t_start, 1),
                "iter_time_s": round(time.time() - t0, 2), "episodes": len(main_eps),
                "ep_return": np.mean([e["return"] for e in main_eps]) if main_eps else float("nan"),
                "ep_length": np.mean([e["length"] for e in main_eps]) if main_eps else float("nan"),
                "success_rate": np.mean([e["success"] for e in main_eps]) if main_eps else float("nan"),
                "wall_contact_rate": np.mean([e["wall_contact"] for e in main_eps]) if main_eps else float("nan"),
                "final_dist": np.mean([e["final_dist"] for e in main_eps]) if main_eps else float("nan"),
                "ent_coef": ent_coef, "action_std": policy.action_std().mean().item(),
                **upd,
            }
            for a in ("translation", "arc_steering", "opposed_couple", "anchoring"):
                row[f"{a}_bouts"] = np.mean([e[f"{a}_num_bouts"] for e in main_eps]) if main_eps else float("nan")
                row[f"{a}_bout_sec"] = np.mean([e[f"{a}_avg_bout_sec"] for e in main_eps]) if main_eps else float("nan")
            metrics_log.log(row)
            if verbose:
                print(f"[{phase['name']} it {it+1:4d}] steps {agent_steps:>10,d} ret {row['ep_return']:8.2f} "
                      f"succ {row['success_rate']:.2f} dist {row['final_dist']:.2f} kl {upd['approx_kl']:.4f} "
                      f"ev {upd['explained_variance']:.2f} std {row['action_std']:.2f} ({row['iter_time_s']}s)", flush=True)

            state = {"global_iter": global_iter, "phase_idx": p_idx, "phase_iter": it + 1, "agent_steps": agent_steps}
            if global_iter % cfg["checkpoint_every"] == 0:
                save_checkpoint(ckpt_dir / "latest.pt", policy, algo, scaler, cfg, state)

            is_last = it + 1 == phase["max_iterations"] or agent_steps >= phase.get("max_agent_steps", float("inf"))
            if (it + 1) % cfg["eval"]["every"] == 0 or is_last:
                rows = []
                for lv in p_levels:
                    rows += evaluate_phase(policy, cfg, lv, phase["team_sizes"],
                                           phase["pos_tol"], phase["rot_tol"], phase["max_steps"])
                for r in rows:
                    eval_log.log({"iter": global_iter, "phase": phase["name"], "agent_steps": agent_steps, **r})
                succ = [r["success_rate"] for r in rows]   # mixed phase: every layout must reach the threshold
                last_eval = rows
                mean_succ = float(np.mean(succ))
                if verbose:
                    print(f"    eval success: "
                          + ", ".join(f"L{r['level']} N{r['n_agents']}={r['success_rate']:.2f}" for r in rows)
                          + (f" (mean {mean_succ:.2f})" if len(rows) > 1 else ""), flush=True)
                if mean_succ > best_by_level.get(tag, -1.0):
                    best_by_level[tag] = mean_succ
                    save_checkpoint(ckpt_dir / f"best_L{tag}.pt", policy, algo, scaler, cfg, state)
                if cfg.get("track_best_official"):
                    # Best checkpoint by validation success at the OFFICIAL tolerances (comparable across phases whose
                    # training tolerances differ). Validation seeds only; the test seeds are never used here.
                    fe = cfg["final_eval"]
                    off = []
                    for lv in p_levels:
                        off += evaluate_phase(policy, cfg, lv, phase["team_sizes"],
                                              fe["pos_tol"], fe["rot_tol"], fe["max_steps"])
                    for r in off:
                        eval_log.log({"iter": global_iter, "phase": phase["name"] + "-official",
                                      "agent_steps": agent_steps, **r})
                    off_succ = float(np.mean([r["success_rate"] for r in off]))
                    if verbose:
                        print(f"    eval official tolerances: "
                              + ", ".join(f"L{r['level']}={r['success_rate']:.2f}" for r in off)
                              + (f" (mean {off_succ:.2f})" if len(off) > 1 else ""), flush=True)
                    key = f"official_L{tag}"
                    if off_succ > best_by_level.get(key, -1.0):
                        best_by_level[key] = off_succ
                        save_checkpoint(ckpt_dir / f"best_official_L{tag}.pt", policy, algo, scaler, cfg, state)
                for lv in sorted({g.level for g in groups} - set(p_levels)):   # practice level(s): forgetting check
                    for r in evaluate_phase(policy, cfg, lv, phase["team_sizes"],
                                            phase["pos_tol"], phase["rot_tol"], phase["max_steps"]):
                        eval_log.log({"iter": global_iter, "phase": phase["name"] + "-practice",
                                      "agent_steps": agent_steps, **r})
                        if verbose:
                            print(f"    eval L{lv} (practice) N{r['n_agents']}={r['success_rate']:.2f}", flush=True)
                # success_rate is a float32 mean (e.g. 95/100 -> 0.949999988), so allow for rounding: with
                # num_envs <= 10,000 episodes a real success-rate step is >= 1e-4, far larger than this tolerance.
                if min(succ) >= phase["threshold"] - 1e-6:
                    advanced = True
                    break
            if is_last:
                break
        save_checkpoint(ckpt_dir / "latest.pt", policy, algo, scaler, cfg, state)
        phase_results.append({
            "phase": phase["name"], "level": tag, "threshold": phase["threshold"],
            "reached_threshold": advanced, "iterations": it + 1,
            "last_eval": {f"L{r['level']}_N{r['n_agents']}": r["success_rate"] for r in (last_eval or [])},
        })
        if verbose:
            status = "PASSED threshold" if advanced else "budget exhausted, advancing anyway (recorded)"
            print(f"=== Phase {phase['name']}: {status}", flush=True)

    # ------------------------------ final evaluation with official tolerances
    fe = cfg["final_eval"]
    final_rows = []
    for level in sorted(set(levels_seen) | set(cfg.get("replay_levels", []))):
        final_rows += evaluate_phase(policy, cfg, level, fe["team_sizes"], fe["pos_tol"], fe["rot_tol"], fe["max_steps"])
    summary = {
        "run_id": run_id, "agent_steps": agent_steps, "iterations": global_iter,
        "wall_time_s": round(time.time() - t_start, 1), "phases": phase_results,
        "best_eval_success_by_level": best_by_level, "final_eval_official_tolerances": final_rows,
        "policy_sha256": policy.actor_parameters_sha256(),
    }
    (run_dir / "final_eval.json").write_text(json.dumps(summary, indent=2))
    if verbose:
        print("\nFinal evaluation (official tolerances):")
        for r in final_rows:
            print(f"  L{r['level']} N{r['n_agents']}: success {r['success_rate']:.2f} "
                  f"final_dist {r['mean_final_dist']:.2f} deadlock {r['deadlock_rate']:.2f}")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train a shared-parameter MAPPO couch-transport policy.")
    ap.add_argument("--config", default="configs/mappo_default.json")
    ap.add_argument("--run_id", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--critic_type", choices=["mappo", "ippo"], default=None)
    ap.add_argument("--noise_sigma", type=float, default=None)
    args = ap.parse_args(argv)
    overrides = {k: v for k, v in {"seed": args.seed, "critic_type": args.critic_type,
                                   "noise_sigma": args.noise_sigma}.items() if v is not None}
    cfg = load_config(args.config, overrides)
    run_id = args.run_id or f"{cfg['run_name']}_{cfg['critic_type']}_s{cfg['seed']}_{time.strftime('%Y%m%d-%H%M%S')}"
    train(cfg, run_id)


if __name__ == "__main__":
    main()
