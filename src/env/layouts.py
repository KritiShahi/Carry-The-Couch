"""Procedural Layout Ladder and Entity Pose Generators for Carry the Couch Together.

Implements the 5-level curriculum progression:
  - Level 1: Open Floor (pure force coordination; couch too heavy for one)
  - Level 2: Obstacle Wall (single dividing partition requiring lateral bypass)
  - Level 3: Narrow Corridor (confined channel requiring heading alignment)
  - Level 4: Narrow Gate (gate width 0.9m < couch length 1.2m, requiring on-the-spot rotation)
  - Level 5: L-Shaped Corner (sequential translation, corner pivot rotation, and secondary translation)
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Tuple, Dict, Any, List, Optional
import torch


@dataclass
class LayoutConfig:
    """Configuration parameters for procedural arena layouts."""
    arena_width: float = 6.0       # meters (X dimension)
    arena_length: float = 6.0      # meters (Y dimension)
    min_goal_dist: float = 1.5     # minimum starting distance from couch to goal
    spawn_radius: float = 0.85     # annular spawn radius around couch
    spawn_radial_jitter: float = 0.15 # radial jitter for agent placement
    # Shape-aware spawn (off by default = original ring): place each agent just outside the couch in its spawn
    # direction, with a clearance of spawn_gap + U(0, spawn_radial_jitter) m. Fixes the ~34% of ring spawns
    # where an agent started overlapping the couch (ring radius 0.85 +/- 0.15 m < 0.87 m corner clearance).
    spawn_shape_aware: bool = False
    spawn_gap: float = 0.05
    spawn_agent_radius: float = 0.2
    # Safe spawn (off by default = original behaviour): after the usual ring placement, any agent that is outside the
    # arena, inside an obstacle or the couch, outside the layout's spawn region, or overlapping another agent is moved
    # to the nearest free slot on concentric rings around the couch (ring spacing spawn_ring_step). Spawns that are
    # already valid are left exactly as they were, and no extra random numbers are drawn, so episodes that were fine
    # before are unchanged. Needed for large teams (N >= 10 overlapped on one ring) and for L2-L5 (the old clamping
    # could push agents onto the couch or each other).
    spawn_safe: bool = False
    # L1 only: keep the couch at least ~min_goal_dist from the goal (see OpenFloorLayout.sample_couch_pose).
    fix_goal_distance: bool = False
    spawn_ring_step: float = 0.45
    spawn_max_rings: int = 6
    # L3: the original couch start (x ~ -2.8) puts the couch's back end ~0.4 m outside the arena edge (x = -3), so no
    # agent can get behind it, and the goal (x ~ 2.8) sticks out the other side. corridor_inset moves both inward
    # (couch x ~ -1.6, goal x ~ 1.6, same jitter), so agents can push from behind. Off by default (reproducibility).
    corridor_inset: bool = False
    corridor_inset_x: float = 1.6
    couch_width: float = 0.6       # meters
    couch_length: float = 1.2      # meters
    couch_mass: float = 40.0       # kg
    floor_friction: float = 0.35    # Coulomb ground friction coefficient
    level: int = 1                 # Progression level (1-5)
    wall_thickness: float = 0.2    # meters
    gate_width: float = 0.9        # meters (Level 4 gate opening)
    corridor_width: float = 1.8    # meters (Level 3 & 5 channel width)


def min_clearance_radius(phi: torch.Tensor, half_l: float, half_w: float, agent_r: float, iters: int = 30) -> torch.Tensor:
    """Smallest distance r from the couch centre along direction phi (couch frame) at which a disc of radius
    agent_r no longer overlaps the half_l x half_w box. Bisection; exact to ~1e-9 m after 30 iterations."""
    d = torch.stack([torch.cos(phi), torch.sin(phi)], dim=-1)
    half = torch.tensor([half_l, half_w], device=phi.device, dtype=phi.dtype)
    lo = torch.zeros_like(phi)
    hi = torch.full_like(phi, half_l + half_w + agent_r + 1.0)
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        q = (mid.unsqueeze(-1) * d).abs() - half
        outside = torch.linalg.vector_norm(q.clamp(min=0.0), dim=-1)   # 0 if the centre is inside the box
        ok = outside >= agent_r
        hi = torch.where(ok, mid, hi)
        lo = torch.where(ok, lo, mid)
    return hi


def disc_box_gap(p: torch.Tensor, centre: torch.Tensor, rot: torch.Tensor, half_x: float, half_y: float) -> torch.Tensor:
    """Distance from points p [..., 2] to a box (centre [..., 2], rotation rot [...], half extents along its own x/y).
    0 when the point is inside the box. Compare with an agent radius to test disc-box overlap."""
    d = p - centre
    c, s = torch.cos(rot), torch.sin(rot)
    local = torch.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)
    half = torch.tensor([half_x, half_y], device=p.device, dtype=p.dtype)
    return torch.linalg.vector_norm((local.abs() - half).clamp(min=0.0), dim=-1)


class BaseLayout(ABC):
    """Abstract base class for all procedural layouts."""

    def __init__(self, config: Optional[LayoutConfig] = None):
        self.config = config or LayoutConfig()

    @abstractmethod
    def get_obstacles(self) -> List[Dict[str, Any]]:
        """Returns static box obstacle specifications for VMAS world creation.
        
        Returns:
            List of dicts with keys: 'name', 'x', 'y', 'length' (dim X), 'width' (dim Y), 'rot'
        """
        pass

    @abstractmethod
    def sample_goal_pose(self, batch_dim: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Samples target goal positions and headings.
        
        Returns:
            pos_goal: Tensor of shape (batch_dim, 2)
            rot_goal: Tensor of shape (batch_dim, 1) in [-pi, pi)
        """
        pass

    @abstractmethod
    def sample_couch_pose(
        self,
        pos_goal: torch.Tensor,
        batch_dim: int,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Samples starting couch pose ensuring clearance from obstacles.
        
        Returns:
            pos_couch: Tensor of shape (batch_dim, 2)
            rot_couch: Tensor of shape (batch_dim, 1) in [-pi, pi)
        """
        pass

    def sample_agent_poses(
        self,
        pos_couch: torch.Tensor,
        num_agents: int,
        batch_dim: int,
        device: torch.device,
        rot_couch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Samples agent poses distributed around an annular ring enclosing the couch."""
        base_angles = torch.linspace(0, 2 * math.pi, num_agents + 1, device=device)[:-1]
        base_angles = base_angles.unsqueeze(0).expand(batch_dim, -1)

        phase_jitter = (torch.rand(batch_dim, 1, device=device) * 2.0 - 1.0) * (math.pi / num_agents)
        angles = base_angles + phase_jitter

        r_jitter = (
            torch.rand(batch_dim, num_agents, device=device) * 2.0 - 1.0
        ) * self.config.spawn_radial_jitter
        r = self.config.spawn_radius + r_jitter
        if self.config.spawn_shape_aware and rot_couch is not None:
            # angle of each spawn direction measured in the couch's own frame
            phi = angles - rot_couch.view(batch_dim, 1)
            r_clear = min_clearance_radius(phi, self.config.couch_length / 2.0, self.config.couch_width / 2.0,
                                           self.config.spawn_agent_radius)
            r = r_clear + self.config.spawn_gap + torch.rand_like(r_clear) * self.config.spawn_radial_jitter

        offset_x = (r * torch.cos(angles)).unsqueeze(-1)
        offset_y = (r * torch.sin(angles)).unsqueeze(-1)
        offsets = torch.cat([offset_x, offset_y], dim=-1)

        pos_agents = pos_couch.unsqueeze(1) + offsets

        dx = pos_couch[:, 0].unsqueeze(1) - pos_agents[:, :, 0]
        dy = pos_couch[:, 1].unsqueeze(1) - pos_agents[:, :, 1]
        target_heading = torch.atan2(dy, dx).unsqueeze(-1)
        heading_noise = (torch.rand_like(target_heading) * 2.0 - 1.0) * 0.2
        rot_agents = target_heading + heading_noise

        if self.config.spawn_safe and rot_couch is not None:
            pos_agents, rot_agents = self._repair_spawn(pos_agents, rot_agents, pos_couch, rot_couch,
                                                        angles[:, 0], heading_noise)
        return pos_agents, rot_agents

    # ------------------------------------------------------------------ safe spawn (spawn_safe=True)
    def spawn_region_ok(self, pos: torch.Tensor) -> torch.Tensor:
        """Layout-specific region agents may start in (e.g. the couch's side of a wall). pos [..., 2] -> bool."""
        return torch.ones(pos.shape[:-1], dtype=torch.bool, device=pos.device)

    def spawn_point_ok(self, pos: torch.Tensor, pos_couch: torch.Tensor, rot_couch: torch.Tensor) -> torch.Tensor:
        """True where an agent disc at pos [B, S, 2] is inside the arena and the spawn region, and clear of every
        obstacle and the couch. pos_couch [B, 2], rot_couch [B, 1]."""
        cfg, r = self.config, self.config.spawn_agent_radius
        margin = 0.02
        ok = (pos[..., 0].abs() <= cfg.arena_width / 2.0 - r - margin) & \
             (pos[..., 1].abs() <= cfg.arena_length / 2.0 - r - margin)
        ok &= self.spawn_region_ok(pos)
        couch_gap = disc_box_gap(pos, pos_couch.unsqueeze(1), rot_couch.view(-1, 1).expand(pos.shape[:-1]),
                                 cfg.couch_length / 2.0, cfg.couch_width / 2.0)
        ok &= couch_gap >= r + margin
        for o in self.get_obstacles():
            centre = torch.tensor([o["x"], o["y"]], device=pos.device, dtype=pos.dtype)
            rot = torch.full(pos.shape[:-1], float(o.get("rot", 0.0)), device=pos.device, dtype=pos.dtype)
            ok &= disc_box_gap(pos, centre, rot, o["length"] / 2.0, o["width"] / 2.0) >= r + margin
        return ok

    def _candidate_slots(self, pos_couch: torch.Tensor, rot_couch: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        """Deterministic candidate spawn points [B, S, 2] on concentric rings just outside the couch. Ring k sits
        spawn_ring_step*k beyond the shape-aware clearance; slots are spaced at least one agent diameter apart."""
        cfg, r = self.config, self.config.spawn_agent_radius
        B, dev = pos_couch.shape[0], pos_couch.device
        slots = []
        for k in range(cfg.spawn_max_rings):
            # ring perimeter ~ couch perimeter offset by the ring's distance; slots every (2r + gap) along it
            dist = r + cfg.spawn_gap + k * cfg.spawn_ring_step
            perim = 2 * (cfg.couch_length + cfg.couch_width) + 2 * math.pi * dist
            m = max(int(perim // (2 * r + cfg.spawn_gap + 0.05)), 4)
            ang = phase.view(B, 1) + torch.arange(m, device=dev).view(1, m) * (2 * math.pi / m)
            phi = ang - rot_couch.view(B, 1)
            rad = min_clearance_radius(phi, cfg.couch_length / 2.0, cfg.couch_width / 2.0, r) \
                + cfg.spawn_gap + k * cfg.spawn_ring_step
            slots.append(pos_couch.unsqueeze(1) + torch.stack([rad * torch.cos(ang), rad * torch.sin(ang)], -1))
        return torch.cat(slots, dim=1)

    def _repair_spawn(self, pos_agents, rot_agents, pos_couch, rot_couch, phase, heading_noise):
        cfg = self.config
        B, N, _ = pos_agents.shape
        min_sep = 2 * cfg.spawn_agent_radius + 0.02
        ok = self.spawn_point_ok(pos_agents, pos_couch, rot_couch)          # [B, N]
        # keep agents in index order; an agent that overlaps an earlier kept agent must move
        for i in range(1, N):
            d = torch.linalg.vector_norm(pos_agents[:, :i] - pos_agents[:, i:i + 1], dim=-1)   # [B, i]
            ok[:, i] &= ~((d < min_sep) & ok[:, :i]).any(dim=1)
        if bool(ok.all()):
            return pos_agents, rot_agents                                    # nothing to repair: unchanged
        pos = pos_agents.clone()
        slots = self._candidate_slots(pos_couch, rot_couch, phase)           # [B, S, 2]
        free = self.spawn_point_ok(slots, pos_couch, rot_couch)              # [B, S]
        for i in range(N):                                                   # block slots near kept agents
            near = torch.linalg.vector_norm(slots - pos[:, i:i + 1], dim=-1) < min_sep
            free &= ~(near & ok[:, i:i + 1])
        for i in range(N):
            need = ~ok[:, i]
            if not bool(need.any()):
                continue
            has = free.any(dim=1) & need
            # first free slot (innermost ring first, then around the ring)
            idx = torch.argmax(free.to(torch.int8), dim=1)
            chosen = slots[torch.arange(B, device=pos.device), idx]
            pos[:, i] = torch.where(has.unsqueeze(-1), chosen, pos[:, i])
            near = torch.linalg.vector_norm(slots - pos[:, i:i + 1], dim=-1) < min_sep
            free &= ~(near & has.unsqueeze(-1))
        moved = ~ok
        dx = pos_couch[:, 0].unsqueeze(1) - pos[:, :, 0]
        dy = pos_couch[:, 1].unsqueeze(1) - pos[:, :, 1]
        rot = torch.where(moved.unsqueeze(-1), torch.atan2(dy, dx).unsqueeze(-1) + heading_noise, rot_agents)
        return pos, rot


class OpenFloorLayout(BaseLayout):
    """Level 1: Open Floor arena without internal obstacles."""

    def get_obstacles(self) -> List[Dict[str, Any]]:
        return []

    def sample_goal_pose(self, batch_dim: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        x_limit = self.config.arena_width / 3.0
        y_limit = self.config.arena_length / 3.0

        pos_x = (torch.rand(batch_dim, 1, device=device) * 2.0 - 1.0) * x_limit
        pos_y = (torch.rand(batch_dim, 1, device=device) * 2.0 - 1.0) * y_limit
        pos_goal = torch.cat([pos_x, pos_y], dim=-1)

        rot_goal = (torch.rand(batch_dim, 1, device=device) * 2.0 - 1.0) * math.pi
        return pos_goal, rot_goal

    def sample_couch_pose(
        self,
        pos_goal: torch.Tensor,
        batch_dim: int,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        angle = torch.rand(batch_dim, 1, device=device) * 2.0 * math.pi
        radius = self.config.min_goal_dist + torch.rand(batch_dim, 1, device=device) * 0.8

        offset = torch.cat([radius * torch.cos(angle), radius * torch.sin(angle)], dim=-1)
        margin = max(self.config.couch_width, self.config.couch_length) + 0.2

        def clamp_to_arena(p):
            p = p.clone()
            p[:, 0] = torch.clamp(p[:, 0], -self.config.arena_width / 2.0 + margin,
                                  self.config.arena_width / 2.0 - margin)
            p[:, 1] = torch.clamp(p[:, 1], -self.config.arena_length / 2.0 + margin,
                                  self.config.arena_length / 2.0 - margin)
            return p

        pos_couch = clamp_to_arena(pos_goal + offset)
        if self.config.fix_goal_distance:
            # The goal can be up to 2.0 m from the centre but the couch is clamped to 1.6 m, so an offset pointing at
            # the arena edge gets pulled back next to the goal (~25% of starts < 1 m, ~4% < 0.3 m). Also try the
            # opposite direction and keep whichever stays farther from the goal. No extra random numbers are drawn.
            alt = clamp_to_arena(pos_goal - offset)
            d1 = torch.linalg.vector_norm(pos_couch - pos_goal, dim=-1, keepdim=True)
            d2 = torch.linalg.vector_norm(alt - pos_goal, dim=-1, keepdim=True)
            pos_couch = torch.where(d2 > d1, alt, pos_couch)

        rot_couch = (torch.rand(batch_dim, 1, device=device) * 2.0 - 1.0) * math.pi
        return pos_couch, rot_couch


class ObstacleWallLayout(BaseLayout):
    """Level 2: Dividing wall partition requiring lateral bypass."""

    def __init__(self, config: Optional[LayoutConfig] = None):
        super().__init__(config)
        self.wall_length_x = self.config.wall_thickness # 0.2m
        self.wall_width_y = 3.0                         # 3.0m partition (leaves 1.5m bypasses at top/bottom)

    def get_obstacles(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "divider_wall",
                "x": 0.0,
                "y": 0.0,
                "length": self.wall_length_x,
                "width": self.wall_width_y,
                "rot": 0.0,
            }
        ]

    def sample_goal_pose(self, batch_dim: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        # Goal placed on right side of wall (X > 1.4m)
        gx = 1.8 + (torch.rand(batch_dim, 1, device=device) * 0.6 - 0.3)
        gy = (torch.rand(batch_dim, 1, device=device) * 2.0 - 1.0) * 1.0
        pos_goal = torch.cat([gx, gy], dim=-1)
        rot_goal = (torch.rand(batch_dim, 1, device=device) * 2.0 - 1.0) * math.pi
        return pos_goal, rot_goal

    def sample_couch_pose(
        self,
        pos_goal: torch.Tensor,
        batch_dim: int,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Couch placed on left side of wall (X in [-1.8, -1.4]m)
        cx = -1.6 + (torch.rand(batch_dim, 1, device=device) * 0.4 - 0.2)
        cy = (torch.rand(batch_dim, 1, device=device) * 2.0 - 1.0) * 0.8
        pos_couch = torch.cat([cx, cy], dim=-1)
        rot_couch = (torch.rand(batch_dim, 1, device=device) * 2.0 - 1.0) * math.pi
        return pos_couch, rot_couch

    def sample_agent_poses(
        self,
        pos_couch: torch.Tensor,
        num_agents: int,
        batch_dim: int,
        device: torch.device,
        rot_couch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pos_agents, rot_agents = super().sample_agent_poses(pos_couch, num_agents, batch_dim, device, rot_couch)
        if not self.config.spawn_safe:   # safe spawn checks the region (spawn_region_ok) instead of clamping
            # Ensure agents do not spawn penetrating or crossing the divider wall at x = 0 or exceeding arena
            x_limit = (self.config.arena_width / 2.0) - 0.25
            y_limit = (self.config.arena_length / 2.0) - 0.25
            wall_clearance = -(self.wall_length_x / 2.0 + 0.25)
            pos_agents[:, :, 0] = torch.clamp(pos_agents[:, :, 0], min=-x_limit, max=wall_clearance)
            pos_agents[:, :, 1] = torch.clamp(pos_agents[:, :, 1], min=-y_limit, max=y_limit)
        return pos_agents, rot_agents

    def spawn_region_ok(self, pos: torch.Tensor) -> torch.Tensor:
        return pos[..., 0] <= -(self.wall_length_x / 2.0 + 0.25)


class NarrowCorridorLayout(BaseLayout):
    """Level 3: Confined horizontal channel requiring heading alignment."""

    def __init__(self, config: Optional[LayoutConfig] = None):
        super().__init__(config)
        self.channel_length = 4.0
        self.channel_width = self.config.corridor_width # 1.8m

    def get_obstacles(self) -> List[Dict[str, Any]]:
        half_w = self.channel_width / 2.0
        wall_th = self.config.wall_thickness
        y_top = half_w + wall_th / 2.0
        y_bot = -(half_w + wall_th / 2.0)
        return [
            {
                "name": "corridor_wall_top",
                "x": 0.0,
                "y": y_top,
                "length": self.channel_length,
                "width": wall_th,
                "rot": 0.0,
            },
            {
                "name": "corridor_wall_bottom",
                "x": 0.0,
                "y": y_bot,
                "length": self.channel_length,
                "width": wall_th,
                "rot": 0.0,
            },
        ]

    def sample_goal_pose(self, batch_dim: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        # Goal at the right exit of corridor
        x0 = self.config.corridor_inset_x if self.config.corridor_inset else 2.8
        gx = x0 + (torch.rand(batch_dim, 1, device=device) * 0.2 - 0.1)
        gy = (torch.rand(batch_dim, 1, device=device) * 2.0 - 1.0) * 0.10
        pos_goal = torch.cat([gx, gy], dim=-1)
        rot_goal = torch.zeros(batch_dim, 1, device=device) # aligned with corridor axis
        return pos_goal, rot_goal

    def sample_couch_pose(
        self,
        pos_goal: torch.Tensor,
        batch_dim: int,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Couch at left entrance of corridor (cleared outside the 4.0m wall along X)
        x0 = self.config.corridor_inset_x if self.config.corridor_inset else 2.8
        cx = -x0 + (torch.rand(batch_dim, 1, device=device) * 0.2 - 0.1)
        cy = (torch.rand(batch_dim, 1, device=device) * 2.0 - 1.0) * 0.10
        pos_couch = torch.cat([cx, cy], dim=-1)
        # Small angular jitter around corridor axis
        rot_couch = (torch.rand(batch_dim, 1, device=device) * 2.0 - 1.0) * 0.15
        return pos_couch, rot_couch

    def sample_agent_poses(
        self,
        pos_couch: torch.Tensor,
        num_agents: int,
        batch_dim: int,
        device: torch.device,
        rot_couch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pos_agents, rot_agents = super().sample_agent_poses(pos_couch, num_agents, batch_dim, device, rot_couch)
        if not self.config.spawn_safe:   # safe spawn checks the region (spawn_region_ok) instead of clamping
            # Clamp within corridor entrance clearance and arena bounds
            x_limit = (self.config.arena_width / 2.0) - 0.25
            y_limit = (self.channel_width / 2.0) - 0.15
            pos_agents[:, :, 0] = torch.clamp(pos_agents[:, :, 0], min=-x_limit, max=x_limit)
            pos_agents[:, :, 1] = torch.clamp(pos_agents[:, :, 1], min=-y_limit, max=y_limit)
        return pos_agents, rot_agents

    def spawn_region_ok(self, pos: torch.Tensor) -> torch.Tensor:
        return pos[..., 1].abs() <= (self.channel_width / 2.0) - 0.15


class NarrowGateLayout(BaseLayout):
    """Level 4: Dividing barrier with gate width 0.9m < couch length 1.2m.
    
    Forces an explicit in-place rotation of 90 degrees before translation through the gate.
    """

    def __init__(self, config: Optional[LayoutConfig] = None):
        super().__init__(config)
        self.gate_w = self.config.gate_width # 0.9m
        self.wall_th = self.config.wall_thickness # 0.2m

    def get_obstacles(self) -> List[Dict[str, Any]]:
        # Central gate opening along Y: [-0.45, 0.45]
        # Arena extends from -3.0 to +3.0
        wall_len_y = (self.config.arena_length - self.gate_w) / 2.0 # (6.0 - 0.9)/2 = 2.55m
        y_top = self.gate_w / 2.0 + wall_len_y / 2.0               # 0.45 + 1.275 = 1.725m
        y_bot = -(self.gate_w / 2.0 + wall_len_y / 2.0)             # -1.725m
        return [
            {
                "name": "gate_wall_top",
                "x": 0.0,
                "y": y_top,
                "length": self.wall_th,
                "width": wall_len_y,
                "rot": 0.0,
            },
            {
                "name": "gate_wall_bottom",
                "x": 0.0,
                "y": y_bot,
                "length": self.wall_th,
                "width": wall_len_y,
                "rot": 0.0,
            },
        ]

    def sample_goal_pose(self, batch_dim: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        # Goal on right side of gate
        gx = 1.9 + (torch.rand(batch_dim, 1, device=device) * 0.4 - 0.2)
        gy = (torch.rand(batch_dim, 1, device=device) * 2.0 - 1.0) * 0.3
        pos_goal = torch.cat([gx, gy], dim=-1)
        rot_goal = torch.zeros(batch_dim, 1, device=device) # aligned with gate passage
        return pos_goal, rot_goal

    def sample_couch_pose(
        self,
        pos_goal: torch.Tensor,
        batch_dim: int,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Couch on left side of gate
        cx = -1.9 + (torch.rand(batch_dim, 1, device=device) * 0.4 - 0.2)
        cy = (torch.rand(batch_dim, 1, device=device) * 2.0 - 1.0) * 0.3
        pos_couch = torch.cat([cx, cy], dim=-1)
        # Orientation perpendicular to gate passage (+- pi/2), requiring 90 deg rotation!
        sign = (torch.randint(0, 2, (batch_dim, 1), device=device) * 2 - 1).float()
        rot_couch = sign * (math.pi / 2.0) + (torch.rand(batch_dim, 1, device=device) * 0.4 - 0.2)
        return pos_couch, rot_couch

    def sample_agent_poses(
        self,
        pos_couch: torch.Tensor,
        num_agents: int,
        batch_dim: int,
        device: torch.device,
        rot_couch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pos_agents, rot_agents = super().sample_agent_poses(pos_couch, num_agents, batch_dim, device, rot_couch)
        if not self.config.spawn_safe:   # safe spawn checks the region (spawn_region_ok) instead of clamping
            x_limit = (self.config.arena_width / 2.0) - 0.25
            y_limit = (self.config.arena_length / 2.0) - 0.25
            pos_agents[:, :, 0] = torch.clamp(pos_agents[:, :, 0], min=-x_limit, max=-0.35)
            pos_agents[:, :, 1] = torch.clamp(pos_agents[:, :, 1], min=-y_limit, max=y_limit)
        return pos_agents, rot_agents

    def spawn_region_ok(self, pos: torch.Tensor) -> torch.Tensor:
        return pos[..., 0] <= -0.35


class LCornerLayout(BaseLayout):
    """Level 5: L-shaped orthogonal corridor requiring translation, pivot turn, and advance."""

    def __init__(self, config: Optional[LayoutConfig] = None):
        super().__init__(config)
        self.corridor_w = self.config.corridor_width # 1.8m
        self.wall_th = self.config.wall_thickness    # 0.2m

    def get_obstacles(self) -> List[Dict[str, Any]]:
        # Corridor approach: vertical along X = -1.0, Y in [-2.5, 0.0]
        # Corridor turn: right turn into horizontal along Y = 1.0, X in [-1.0, 2.5]
        # Inner corner boundaries at x = -0.1, y = 0.1
        # Outer corner boundaries at x = -1.9, y = 1.9
        return [
            # Inner vertical wall
            {
                "name": "inner_vert_wall",
                "x": -0.1,
                "y": -1.3,
                "length": self.wall_th,
                "width": 2.4,
                "rot": 0.0,
            },
            # Inner horizontal wall
            {
                "name": "inner_horiz_wall",
                "x": 1.3,
                "y": 0.1,
                "length": 2.4,
                "width": self.wall_th,
                "rot": 0.0,
            },
            # Outer vertical wall
            {
                "name": "outer_vert_wall",
                "x": -1.9,
                "y": -0.4,
                "length": self.wall_th,
                "width": 4.2,
                "rot": 0.0,
            },
            # Outer horizontal wall
            {
                "name": "outer_horiz_wall",
                "x": 0.4,
                "y": 1.9,
                "length": 4.2,
                "width": self.wall_th,
                "rot": 0.0,
            },
        ]

    def sample_goal_pose(self, batch_dim: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        # Goal at the end of the horizontal leg (X in [1.9, 2.1], Y centered at 1.0)
        gx = 2.0 + (torch.rand(batch_dim, 1, device=device) * 0.2 - 0.1)
        gy = 1.0 + (torch.rand(batch_dim, 1, device=device) * 0.1 - 0.05)
        pos_goal = torch.cat([gx, gy], dim=-1)
        rot_goal = torch.zeros(batch_dim, 1, device=device) # facing east (+X)
        return pos_goal, rot_goal

    def sample_couch_pose(
        self,
        pos_goal: torch.Tensor,
        batch_dim: int,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Couch at bottom entrance of vertical leg (X centered at -1.0, Y in [-2.1, -1.9])
        cx = -1.0 + (torch.rand(batch_dim, 1, device=device) * 0.1 - 0.05)
        cy = -2.0 + (torch.rand(batch_dim, 1, device=device) * 0.2 - 0.1)
        pos_couch = torch.cat([cx, cy], dim=-1)
        # Heading facing north toward the turn (+pi/2)
        rot_couch = math.pi / 2.0 + (torch.rand(batch_dim, 1, device=device) * 0.2 - 0.1)
        return pos_couch, rot_couch

    def sample_agent_poses(
        self,
        pos_couch: torch.Tensor,
        num_agents: int,
        batch_dim: int,
        device: torch.device,
        rot_couch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pos_agents, rot_agents = super().sample_agent_poses(pos_couch, num_agents, batch_dim, device, rot_couch)
        if not self.config.spawn_safe:   # safe spawn checks the region (spawn_region_ok) instead of clamping
            y_limit = (self.config.arena_length / 2.0) - 0.25
            pos_agents[:, :, 0] = torch.clamp(pos_agents[:, :, 0], min=-1.75, max=-0.25)
            pos_agents[:, :, 1] = torch.clamp(pos_agents[:, :, 1], min=-y_limit, max=y_limit)
        return pos_agents, rot_agents

    def spawn_region_ok(self, pos: torch.Tensor) -> torch.Tensor:
        return (pos[..., 0] >= -1.75) & (pos[..., 0] <= -0.25)


def get_layout(level: int = 1, config: Optional[LayoutConfig] = None) -> BaseLayout:
    """Factory function returning the Layout instance for a given curriculum progression level."""
    cfg = config or LayoutConfig(level=level)
    cfg.level = level

    layout_map = {
        1: OpenFloorLayout,
        2: ObstacleWallLayout,
        3: NarrowCorridorLayout,
        4: NarrowGateLayout,
        5: LCornerLayout,
    }

    if level not in layout_map:
        raise ValueError(f"Invalid layout level {level}. Supported levels: 1 to 5.")

    return layout_map[level](cfg)


class SymmetricDeadlockLayout(OpenFloorLayout):
    """Diagnostic layout for the symmetry-breaking / noise ablation (Milestone 2, Sec. 6.2).

    Couch centred at the origin (heading 0), goal straight ahead at (+goal_dist, 0) with
    heading 0, and agents placed mirror-symmetrically about the couch's long axis with
    identical speeds (zero) and mirrored headings. Fully deterministic: no randomness in poses.
    """

    def __init__(self, config: Optional[LayoutConfig] = None, goal_dist: float = 1.5):
        super().__init__(config)
        self.goal_dist = goal_dist

    def sample_goal_pose(self, batch_dim: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        pos_goal = torch.tensor([[self.goal_dist, 0.0]], device=device).expand(batch_dim, 2).clone()
        rot_goal = torch.zeros(batch_dim, 1, device=device)
        return pos_goal, rot_goal

    def sample_couch_pose(
        self, pos_goal: torch.Tensor, batch_dim: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(batch_dim, 2, device=device), torch.zeros(batch_dim, 1, device=device)

    def sample_agent_poses(
        self, pos_couch: torch.Tensor, num_agents: int, batch_dim: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Evenly spaced on a ring starting at +90 deg => mirror-symmetric about the x-axis for N=2.
        angles = torch.linspace(0, 2 * math.pi, num_agents + 1, device=device)[:-1] + math.pi / 2
        r = self.config.spawn_radius
        offsets = torch.stack([r * torch.cos(angles), r * torch.sin(angles)], dim=-1)
        pos_agents = pos_couch.unsqueeze(1) + offsets.unsqueeze(0)
        heading = torch.atan2(-offsets[:, 1], -offsets[:, 0])  # face the couch centre
        rot_agents = heading.view(1, num_agents, 1).expand(batch_dim, num_agents, 1).clone()
        return pos_agents, rot_agents
