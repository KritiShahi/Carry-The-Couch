"""Privileged scripted controller (reference / solvability check, Milestone 2 Sec. 1.4).

PRIVILEGED: reads global simulator state and uses agent indices to assign contact slots.
It is NOT a valid leaderboard entry; it exists only to answer "is this layout solvable
within the time limit at all?". It has no obstacle avoidance, so it is meaningful on L1 only.

Strategy per env:
  * push mode   (couch far from goal): agents line up behind the face opposite the goal
                 direction and push through it; differential push strength adds torque
                 toward the goal heading.
  * rotate mode (couch near goal): agents split into two groups that push opposite long
                 faces at opposite ends (an opposed couple) to rotate in place.
"""
from __future__ import annotations

import math
from typing import List

import torch

from ..training.state import wrap_angle


def _rot(v: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
    c, s = ang.cos(), ang.sin()
    return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


class ScriptedPrivilegedController:
    def __init__(self, k_torque: float = 1.5, near_dist: float = 0.25, standoff: float = 0.35,
                 min_push_strength: float = 0.2, min_rot_strength: float = 0.15):
        # min_*_strength: lowest fraction of full push force. Defaults are the original values. On a heavy couch the
        # floor friction (0.35 * mass) exceeds a weak push, so raise them (e.g. 0.8) or the couch never moves.
        self.min_push_strength = min_push_strength
        self.min_rot_strength = min_rot_strength
        self.k_torque = k_torque
        self.near_dist = near_dist
        self.standoff = standoff
        self.rotate_mode = None
        self.face = None

    def reset(self):
        self.rotate_mode = None
        self.face = None

    @torch.no_grad()
    def act(self, env) -> List[torch.Tensor]:
        sc = env.scenario
        couch, goal = sc.couch, sc.goal
        B = couch.state.pos.shape[0]
        N = len(sc.world.agents)
        dev = couch.state.pos.device
        a_half = sc.layout_config.couch_length / 2.0   # half extent along couch x
        b_half = sc.layout_config.couch_width / 2.0    # half extent along couch y
        r_agent = sc.world.agents[0].shape.radius

        p_c = couch.state.pos
        th_c = couch.state.rot.squeeze(-1)
        to_goal = goal.state.pos - p_c
        dist = torch.linalg.vector_norm(to_goal, dim=-1)
        rot_err = wrap_angle(sc.target_rot.squeeze(-1) - th_c)

        if self.rotate_mode is None or self.rotate_mode.shape[0] != B:
            self.rotate_mode = torch.zeros(B, dtype=torch.bool, device=dev)
        self.rotate_mode = torch.where(dist < self.near_dist, torch.ones_like(self.rotate_mode), self.rotate_mode)
        self.rotate_mode = torch.where(dist > 2.0 * self.near_dist, torch.zeros_like(self.rotate_mode), self.rotate_mode)

        # ---------- push mode: push through the face whose outward normal points away from the goal ----------
        # Faces (couch frame outward normals): 0:+x  1:-x  2:+y  3:-y.  Hysteresis keeps the chosen
        # face until it becomes clearly wrong, so agents do not keep running around the couch.
        u_c = _rot(to_goal / dist.clamp(min=1e-6).unsqueeze(-1), -th_c)    # goal dir in couch frame
        normals = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=dev)
        score = -(u_c @ normals.T)                                         # (B, 4): alignment of push with goal
        best = score.argmax(-1)
        if self.face is None or self.face.shape[0] != B:
            self.face = best.clone()
        cur_score = score.gather(1, self.face.unsqueeze(-1)).squeeze(-1)
        self.face = torch.where(cur_score < 0.35, best, self.face)
        n_c = normals[self.face]
        use_long = self.face >= 2
        t_c = torch.stack([-n_c[:, 1], n_c[:, 0]], -1)                    # tangent along the face
        face_half = torch.where(use_long, torch.full_like(dist, a_half), torch.full_like(dist, b_half))
        face_off = torch.where(use_long, torch.full_like(dist, b_half), torch.full_like(dist, a_half))

        torque_des = self.k_torque * rot_err - 0.5 * couch.state.ang_vel.squeeze(-1)

        actions = []
        self.last_debug = {}
        for i, agent in enumerate(sc.world.agents):
            p_a = agent.state.pos
            # ----- push-mode slot -----
            s = (i - (N - 1) / 2.0) / max((N - 1) / 2.0, 1.0) * 0.7 if N > 1 else 0.0
            s = torch.as_tensor(s, device=dev)
            slot_c = n_c * (face_off + r_agent).unsqueeze(-1) + t_c * (s * face_half).unsqueeze(-1)
            push_dir_c = -n_c
            # torque of this push about the couch centre (z of r x F, couch frame)
            tau = slot_c[:, 0] * push_dir_c[:, 1] - slot_c[:, 1] * push_dir_c[:, 0]
            strength = (1.0 + torch.tanh(torque_des * tau)).clamp(self.min_push_strength, 1.0)

            # ----- rotate-mode slot (opposed couple) -----
            grp = 1.0 if i % 2 == 0 else -1.0
            sgn = torch.sign(rot_err + 1e-9)
            # Group grp pushes the y = grp*b face at x = grp*xr with force -grp*e_y.
            # Torque (z) = x*Fy - y*Fx = (grp*xr)*(-grp*f) = -xr*f, so xr = -sgn*0.75a gives
            # torque with the sign of rot_err for BOTH groups (a pure couple, no net force).
            xr = -sgn * 0.75 * a_half
            rot_slot_c = torch.stack([grp * xr, grp * (b_half + r_agent) * torch.ones_like(sgn)], -1)
            rot_dir_c = torch.stack([torch.zeros_like(sgn), -grp * torch.ones_like(sgn)], -1)
            rot_strength = torch.clamp(abs(rot_err) * 3.0, self.min_rot_strength, 1.0)

            rm = self.rotate_mode.unsqueeze(-1)
            slot_c_all = torch.where(rm, rot_slot_c, slot_c)
            dir_c_all = torch.where(rm, rot_dir_c, push_dir_c)
            str_all = torch.where(self.rotate_mode, rot_strength, strength)

            slot_w = p_c + _rot(slot_c_all, th_c)
            normal_w = _rot(-dir_c_all, th_c)                               # outward normal at the slot
            dir_w = _rot(dir_c_all, th_c)
            standoff_w = slot_w + normal_w * self.standoff

            to_slot = slot_w - p_a
            rel = p_a - slot_w
            n_dist = (rel * normal_w).sum(-1)                                # distance behind the face
            t_w = torch.stack([-normal_w[:, 1], normal_w[:, 0]], -1)
            lat = (rel * t_w).sum(-1)                                        # lateral offset from slot
            # "In lane": behind the face, near the slot laterally -> drive in and push.
            in_lane = (n_dist > -0.3) & (n_dist < self.standoff + 0.2) & (lat.abs() < 0.15)

            # Otherwise navigate to the standoff point, circling the couch if it is in the way.
            to_stand = standoff_w - p_a
            nav = to_stand / torch.linalg.vector_norm(to_stand, dim=-1, keepdim=True).clamp(min=1e-6)
            radial = p_a - p_c
            rd = torch.linalg.vector_norm(radial, dim=-1, keepdim=True).clamp(min=1e-6)
            radial = radial / rd
            tgt_rel = standoff_w - p_c
            cross = radial[:, 0] * tgt_rel[:, 1] - radial[:, 1] * tgt_rel[:, 0]
            tangent = torch.stack([-radial[:, 1], radial[:, 0]], -1) * torch.sign(cross + 1e-9).unsqueeze(-1)
            cos_ang = (radial * tgt_rel).sum(-1) / torch.linalg.vector_norm(tgt_rel, dim=-1).clamp(min=1e-6)
            blocked = (cos_ang < 0.6) & (rd.squeeze(-1) < a_half + 0.6)
            circ = tangent + 0.6 * radial
            circ = circ / torch.linalg.vector_norm(circ, dim=-1, keepdim=True).clamp(min=1e-6)
            nav = torch.where(blocked.unsqueeze(-1), circ, nav)

            push = dir_w * str_all.unsqueeze(-1) - 2.0 * lat.unsqueeze(-1) * t_w   # push + lateral correction
            act_w = torch.where(in_lane.unsqueeze(-1), push, nav)
            self.last_debug[i] = dict(in_lane=in_lane, act_w=act_w, n_dist=n_dist, lat=lat)

            # world -> body frame
            act_b = _rot(act_w, -agent.state.rot.squeeze(-1))
            actions.append(act_b.clamp(-1.0, 1.0))
        return actions
