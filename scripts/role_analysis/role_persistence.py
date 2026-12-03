#!/usr/bin/env python3
"""Do v16 robots keep their roles? Per-step role labels and role persistence for one layout, N = 2..12.

Setup (same as the 3D demo replays): checkpoint s0, test seed 777, 100 episodes per team size, 20 kg couch,
solid walls, L3 corridor inset, official tolerances 0.2 m / 0.15 rad, 500 steps (1,000 on L2 / L5), private
noise sigma 0.05 (the training value). Each episode is analysed up to its own end (success or timeout).

Role of robot i at each step (PROJECT_PLAN.md Milestone 4 rules; thresholds as in ActionTracker):
  free    not touching the couch
  anchor  touching, own speed < 0.01 m/s, couch turning (|w| >= 0.02 rad/s)
  push    touching, couch moving (>= 0.02 m/s), push along the couch's motion: F.v_hat > 0.7 |F|
  steer   touching, push mainly turns the couch: |tau| / (|F| L_couch) > 0.5
  other   touching but none of the above (pushing sideways, braking, or near-zero push)
Labels are smoothed with a 0.5 s (10-step) sliding mode so one-step flicker is not counted as a switch.

Persistence, per robot and episode:
  dominant share  fraction of the robot's steps spent in its most common role (1 = one role all episode)
  bout length     mean length of an unbroken run of one role, in seconds
  switches        role changes per robot per 10 s
  specialisation  normalised mutual information I(robot; role) / H(role) within the episode: 0 = every robot
                  has the same role mix (robots take turns), 1 = each robot always has a role of its own
Null model: at every step the team's labels are shuffled among its robots (keeps how many robots are in each
role at each moment, removes which robot holds it). 200 shuffles; p = (shuffles >= observed + 1) / 201.
  contact dominant share  as dominant share, but only over the robot's touching steps (push/steer/anchor/other)

    .venv/bin/python scripts/role_analysis/role_persistence.py LEVEL   -> artifacts/role_v16/L<level>.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import torch  # noqa: E402
from src.env.wrappers import LONG_ROUTE_MAX_STEPS, make_couch_env, resolve_max_steps  # noqa: E402
from src.training.evaluate import policy_act_fn  # noqa: E402
from src.training.train import load_policy  # noqa: E402

SIZES = (2, 3, 4, 5, 6, 8, 10, 12)
ROLES = ("free", "anchor", "push", "steer", "other")
B, SEED, DT, SMOOTH, SHUFFLES = 100, 777, 0.05, 10, 200
V_MOVE, W_TURN, V_STILL, PUSH_COS, STEER_RATIO, F_MIN = 0.02, 0.02, 0.01, 0.7, 0.5, 1e-6
torch.set_num_threads(1)


@torch.no_grad()
def rollout(act, level, n):
    T = resolve_max_steps(500, level, LONG_ROUTE_MAX_STEPS)
    env = make_couch_env(num_envs=B, n_agents=n, layout_level=level, seed=SEED, max_steps=T, obs_mode="structured",
                         success_pos_tol=0.2, success_rot_tol=0.15, couch_mass=20.0, shape_aware_spawn=True,
                         safe_spawn=True, fix_goal_distance=True, corridor_inset=True, solid_walls=True,
                         **act.env_kwargs)
    sc = env.scenario
    L = float(sc.layout_config.couch_length)
    obs = env.reset()
    labels = np.zeros((T, B, n), dtype=np.int8)
    done = torch.zeros(B, dtype=torch.bool)
    succ = torch.zeros(B, dtype=torch.bool)
    end = torch.full((B,), T)
    for t in range(T):
        obs, _, dones, infos = env.step(act(obs, env))
        couch = sc.couch.state
        v = couch.vel                                                                  # [B, 2]
        speed_c = v.norm(dim=-1)
        v_hat = v / speed_c.clamp(min=1e-9).unsqueeze(-1)
        turning = couch.ang_vel.reshape(-1).abs() >= W_TURN
        moving = speed_c >= V_MOVE
        contact = sc._agent_couch_contacts()                                           # [B, n]
        lab = torch.zeros(B, n, dtype=torch.int8)
        for i, ag in enumerate(sc.world.agents):
            F = ag.state.force                                                         # world-frame push [B, 2]
            fn = F.norm(dim=-1)
            r = ag.state.pos - couch.pos
            tau = r[:, 0] * F[:, 1] - r[:, 1] * F[:, 0]
            is_push = moving & ((F * v_hat).sum(-1) > PUSH_COS * fn) & (fn > F_MIN)
            is_steer = (tau.abs() > STEER_RATIO * fn * L) & (fn > F_MIN)
            is_anchor = turning & (ag.state.vel.norm(dim=-1) < V_STILL)
            li = torch.full((B,), 4, dtype=torch.int8)                                 # other
            li = torch.where(is_steer, torch.tensor(3, dtype=torch.int8), li)
            li = torch.where(is_push, torch.tensor(2, dtype=torch.int8), li)
            li = torch.where(is_anchor, torch.tensor(1, dtype=torch.int8), li)
            lab[:, i] = torch.where(contact[:, i], li, torch.tensor(0, dtype=torch.int8))
        labels[t] = lab.numpy()
        live = ~done
        succ |= live & infos[0]["success"]
        newly = live & dones
        end = torch.where(newly, torch.full_like(end, t + 1), end)
        done |= dones
        if done.all():
            break
    return labels, end.numpy(), succ.numpy()


def smooth(seq):
    """Sliding mode over SMOOTH steps (centred) for one robot's label sequence."""
    if len(seq) < SMOOTH:
        return seq
    oh = np.eye(len(ROLES), dtype=np.int32)[seq]                                       # [T, R]
    cs = np.vstack([np.zeros((1, len(ROLES)), np.int32), np.cumsum(oh, 0)])
    h = SMOOTH // 2
    idx = np.arange(len(seq))
    lo, hi = np.clip(idx - h, 0, len(seq)), np.clip(idx + SMOOTH - h, 0, len(seq))
    return (cs[hi] - cs[lo]).argmax(1).astype(np.int8)


def nmi(lab):
    """I(robot; role) / H(role) for one episode, lab [T, n]."""
    T, n = lab.shape
    c = np.zeros((n, len(ROLES)))
    for i in range(n):
        c[i] = np.bincount(lab[:, i], minlength=len(ROLES))
    p = c / c.sum()
    pr, pa = p.sum(0), p.sum(1)
    h = -(pr[pr > 0] * np.log(pr[pr > 0])).sum()
    if h < 1e-9:
        return np.nan
    nz = p > 0
    mi = (p[nz] * np.log(p[nz] / (pa[:, None] * pr[None, :])[nz])).sum()
    return mi / h


def persistence(lab):
    """Per-robot dominant share, bout lengths and switch rate for one episode, lab [T, n]."""
    T, n = lab.shape
    dom, sw, bouts, cdom = [], [], {r: [] for r in range(len(ROLES))}, []
    for i in range(n):
        s = lab[:, i]
        dom.append(np.bincount(s, minlength=len(ROLES)).max() / T)
        c = np.bincount(s, minlength=len(ROLES))[1:]
        if c.sum() >= 20:                                                              # >= 1 s touching
            cdom.append(c.max() / c.sum())
        cut = np.flatnonzero(np.diff(s)) + 1
        sw.append(len(cut) / (T * DT) * 10)
        for seg in np.split(s, cut):
            bouts[int(seg[0])].append(len(seg) * DT)
    return dom, sw, bouts, cdom


def analyse(labels, end, succ, rng):
    out = {"episodes": int(len(end)), "success_rate": float(succ.mean())}
    eps = []
    for b in range(len(end)):
        T = int(end[b])
        if T < 2 * SMOOTH:
            continue
        lab = np.stack([smooth(labels[:T, b, i]) for i in range(labels.shape[2])], 1)
        eps.append(lab)
    share = np.zeros(len(ROLES))
    dom_all, sw_all, bouts_all = [], [], {r: [] for r in range(len(ROLES))}
    nmi_obs, nmi_null, dom_null, cdom_all, cdom_null = [], [], [], [], []
    for lab in eps:
        share += np.bincount(lab.ravel(), minlength=len(ROLES))
        d, s, bt, cd = persistence(lab)
        dom_all += d
        cdom_all += cd
        sw_all += s
        for r in bt:
            bouts_all[r] += bt[r]
        nmi_obs.append(nmi(lab))
        # null: shuffle which robot holds which label at every step
        nn, dn, cn = [], [], []
        for _ in range(SHUFFLES):
            perm = rng.random(lab.shape).argsort(1)
            sh = np.take_along_axis(lab, perm, 1)
            nn.append(nmi(sh))
            d2, _, _, c2 = persistence(sh)
            dn.append(np.mean(d2))
            if c2:
                cn.append(np.mean(c2))
        nmi_null.append(nn)
        dom_null.append(dn)
        if cn:
            cdom_null.append(np.mean(cn))
    nmi_obs = np.array(nmi_obs, float)
    nmi_null = np.array(nmi_null, float)                                               # [E, S]
    ok = ~np.isnan(nmi_obs)
    obs_mean = float(np.nanmean(nmi_obs))
    null_means = np.nanmean(nmi_null[ok], 0)                                           # [S]
    out.update({
        "role_share": {ROLES[r]: float(share[r] / share.sum()) for r in range(len(ROLES))},
        "dominant_share": float(np.mean(dom_all)),
        "dominant_share_null": float(np.mean(dom_null)),
        "switches_per_10s": float(np.mean(sw_all)),
        "contact_dominant_share": float(np.mean(cdom_all)) if cdom_all else None,
        "contact_dominant_share_null": float(np.mean(cdom_null)) if cdom_null else None,
        "bout_s": {ROLES[r]: (float(np.mean(bouts_all[r])) if bouts_all[r] else None) for r in range(len(ROLES))},
        "bout_s_median": {ROLES[r]: (float(np.median(bouts_all[r])) if bouts_all[r] else None)
                          for r in range(len(ROLES))},
        "specialisation": obs_mean,
        "specialisation_null": float(null_means.mean()),
        "specialisation_p": float((np.sum(null_means >= obs_mean) + 1) / (len(null_means) + 1)),
        "episodes_analysed": int(len(eps)),
    })
    return out


def main():
    level = int(sys.argv[1])
    sizes = [int(x) for x in sys.argv[2:]] or SIZES
    act = policy_act_fn(load_policy(str(ROOT / "checkpoints/mappo_mix_v16_s0/latest.pt")))
    rng = np.random.default_rng(level)
    out_dir = ROOT / "artifacts/role_v16"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"level": level, "sizes": {}}
    for n in sizes:
        if hasattr(act, "reset"):
            act.reset()
        labels, end, succ = rollout(act, level, n)
        r = analyse(labels, end, succ, rng)
        res["sizes"][str(n)] = r
        sh = r["role_share"]
        print(f"L{level} N{n:2d} succ {r['success_rate']:.0%} | free {sh['free']:.0%} push {sh['push']:.0%} "
              f"steer {sh['steer']:.0%} anchor {sh['anchor']:.0%} other {sh['other']:.0%} | dominant "
              f"{r['dominant_share']:.2f} (null {r['dominant_share_null']:.2f}) | touching-dominant "
              f"{r['contact_dominant_share']:.2f} (null {r['contact_dominant_share_null']:.2f}) | sw/10s "
              f"{r['switches_per_10s']:.1f} | spec {r['specialisation']:.3f} "
              f"(null {r['specialisation_null']:.3f}, p {r['specialisation_p']:.3f})", flush=True)
        (out_dir / f"L{level}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
