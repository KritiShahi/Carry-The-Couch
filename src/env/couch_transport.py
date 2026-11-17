"""Vectorized Multi-Agent Couch Transport Simulation Scenario for VMAS."""
import dataclasses
import math
from typing import Dict, List, Optional, Tuple, Union
import torch

from vmas.simulator.core import Agent, Box, Entity, Landmark, Sphere, World
from vmas.simulator.dynamics.common import Dynamics
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.utils import Color

from src.body.design import BodyDesign
from src.body.factory import CreatureFactory
from .layouts import BaseLayout, LayoutConfig, get_layout


class PlanarThrustDynamics(Dynamics):
    """Translates body-frame 2D continuous action in [-1, 1]^2 into rotated world thrust."""

    @property
    def needed_action_size(self) -> int:
        return 2

    def process_action(self) -> None:
        raw_u = self.agent.action.u
        if raw_u is None:
            return

        clamped_action = torch.clamp(raw_u[:, :2], -1.0, 1.0)
        self.agent.prev_action = clamped_action.clone()
        force_body = clamped_action * self.agent.push_force

        theta = self.agent.state.rot.squeeze(-1)
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)

        f_world_x = cos_t * force_body[:, 0] - sin_t * force_body[:, 1]
        f_world_y = sin_t * force_body[:, 0] + cos_t * force_body[:, 1]
        self.agent.state.force = torch.stack([f_world_x, f_world_y], dim=-1)


class ActionTracker:
    """Vectorized action category, bout frequency, and duration tracker across batch environments.
    
    Tracks 6 distinct physical action categories:
      1. translation: pure linear couch translation under cooperative thrust
      2. arc_steering: simultaneous linear translation and rotational steering
      3. opposed_couple: pure in-place rotation from opposing distal forces
      4. anchoring: stationary pivot friction while peers swing load
      5. repositioning: disengaged transit to a new contact boundary
      6. back_off: reversing or pulling away from boundary/obstacle
    """

    CATEGORIES = [
        "translation",
        "arc_steering",
        "opposed_couple",
        "anchoring",
        "repositioning",
        "back_off",
    ]

    def __init__(self, batch_dim: int, dt: float = 0.05, device: torch.device = torch.device("cpu")):
        self.batch_dim = batch_dim
        self.dt = dt
        self.device = device
        self.num_cats = len(self.CATEGORIES)

        # Cumulative step counters: shape (batch_dim, num_cats)
        self.step_counts = torch.zeros(batch_dim, self.num_cats, device=device)
        # Distinct maneuver bouts: shape (batch_dim, num_cats)
        self.bout_counts = torch.zeros(batch_dim, self.num_cats, device=device)
        # Prior active state for transition/rising-edge detection: shape (batch_dim, num_cats)
        self.prev_active = torch.zeros(batch_dim, self.num_cats, dtype=torch.bool, device=device)
        # Current active state: shape (batch_dim, num_cats)
        self.current_active = torch.zeros(batch_dim, self.num_cats, dtype=torch.bool, device=device)

    def reset_at(self, env_index: Optional[int] = None) -> None:
        """Resets counters across all environments or a specific environment index."""
        if env_index is None:
            self.step_counts.zero_()
            self.bout_counts.zero_()
            self.prev_active.zero_()
            self.current_active.zero_()
        else:
            self.step_counts[env_index].zero_()
            self.bout_counts[env_index].zero_()
            self.prev_active[env_index].zero_()
            self.current_active[env_index].zero_()

    def update(self, couch: Landmark, agents: List[Agent], world: World,
               contacts: Optional[torch.Tensor] = None) -> None:
        """Evaluates physical kinematic and contact states and updates bout and duration counters."""
        v_c = torch.linalg.vector_norm(couch.state.vel, dim=-1)
        w_c = torch.abs(couch.state.ang_vel.squeeze(-1))

        v_thresh = 0.02
        w_thresh = 0.02
        v_still = 0.01

        # Check contact across all agents ([B, n_agents]; reuse the scenario's per-step cache if given)
        if contacts is None:
            contacts = torch.stack([world.is_overlapping(a, couch) for a in agents], dim=-1)
        any_contact = contacts.any(dim=-1)

        # 1. Translation: Active linear speed, minimal rotation, in contact
        is_trans = any_contact & (v_c >= v_thresh) & (w_c < w_thresh)

        # 2. Arc Steering: Active linear speed AND active rotation, in contact
        is_arc = any_contact & (v_c >= v_thresh) & (w_c >= w_thresh)

        # 3. Opposed Couple: Low linear speed, active rotation, in contact
        is_couple = any_contact & (v_c < v_thresh) & (w_c >= w_thresh)

        # 4. Anchoring: Couch is rotating, and at least one agent is in contact and still
        is_anchor = torch.zeros(self.batch_dim, dtype=torch.bool, device=self.device)
        # 5. Repositioning: Agent not in contact, moving toward/around couch
        is_reposition = torch.zeros(self.batch_dim, dtype=torch.bool, device=self.device)
        # 6. Back Off: Agent moving radially away from couch
        is_backoff = torch.zeros(self.batch_dim, dtype=torch.bool, device=self.device)

        for i, a in enumerate(agents):
            in_contact = contacts[:, i]
            speed_a = torch.linalg.vector_norm(a.state.vel, dim=-1)
            to_couch = couch.state.pos - a.state.pos
            dist_c = torch.linalg.vector_norm(to_couch, dim=-1).clamp(min=1e-6)
            dir_to_couch = to_couch / dist_c.unsqueeze(-1)
            radial_vel = torch.sum(a.state.vel * dir_to_couch, dim=-1)

            # Anchoring: in contact with rotating couch while staying stationary
            is_anchor |= (in_contact & (speed_a < v_still) & (w_c >= w_thresh))
            # Repositioning: not in contact, moving actively toward/along couch
            is_reposition |= (~in_contact & (speed_a >= v_thresh) & (radial_vel >= 0))
            # Back off: velocity directed away from couch
            is_backoff |= (radial_vel < -v_still)

        active = torch.stack([is_trans, is_arc, is_couple, is_anchor, is_reposition, is_backoff], dim=-1)
        self.current_active = active

        # Accumulate step counts
        self.step_counts += active.float()

        # Rising edge detection: false -> true indicates the start of a new bout
        new_bouts = active & (~self.prev_active)
        self.bout_counts += new_bouts.float()
        self.prev_active = active.clone()

    def get_metrics(self) -> Dict[str, torch.Tensor]:
        """Calculates step counts, bout counts, time taken (sec), time pct, and average bout duration."""
        time_sec = self.step_counts * self.dt
        total_time = torch.sum(time_sec, dim=-1, keepdim=True).clamp(min=1e-6)
        time_pct = (time_sec / total_time) * 100.0

        # Average time taken by bout (in seconds): time_sec / num_bouts (0 if num_bouts == 0)
        safe_bouts = torch.clamp(self.bout_counts, min=1.0)
        avg_bout_duration_sec = torch.where(
            self.bout_counts > 0,
            time_sec / safe_bouts,
            torch.zeros_like(time_sec),
        )

        metrics = {}
        for idx, name in enumerate(self.CATEGORIES):
            metrics[f"{name}_active"] = self.current_active[:, idx]
            metrics[f"{name}_steps"] = self.step_counts[:, idx]
            metrics[f"{name}_num_bouts"] = self.bout_counts[:, idx]
            metrics[f"{name}_time_sec"] = time_sec[:, idx]
            metrics[f"{name}_time_pct"] = time_pct[:, idx]
            metrics[f"{name}_avg_bout_duration_sec"] = avg_bout_duration_sec[:, idx]

        return metrics


class CouchTransportScenario(BaseScenario):
    """VMAS Scenario for Level 1: Open Floor Couch Transport.
    
    A homogeneous team of N identical box creatures (running shared policy weights
    with zero identity leakage) must cooperatively transport a heavy couch across a flat
    floor to a target pose.
    """

    def __init__(
        self,
        n_agents: int = 2,
        body_design: Optional[BodyDesign] = None,
        layout_config: Optional[LayoutConfig] = None,
        layout: Optional[BaseLayout] = None,
        layout_level: Optional[int] = None,
        noise_sigma: float = 0.05,
        max_steps: int = 500,
        success_pos_tol: float = 0.2,   # meters
        success_rot_tol: float = 0.15,  # radians (~8.5 degrees)
        progress_weight: float = 1.0,
        alignment_weight: float = 0.5,
        contact_bonus: float = 0.05,
        effort_penalty_weight: float = 0.01,
        success_bonus: float = 50.0,
        wall_collision_penalty: float = 0.05,
        obs_mode: str = "flat",
        couch_mass: Optional[float] = None,
        gate_contact_on_progress: bool = False,
        contact_progress_eps: float = 1e-3,
        position_weight: float = 0.0,
        spawn_behind_prob: float = 0.0,
        spawn_behind_dist: float = 1.0,
        spawn_behind_spread: float = 0.3,
        shape_aware_spawn: bool = False,
        near_goal_rot_boost: float = 0.0,
        near_goal_radius: float = 0.5,
        goal_rot_range: Optional[float] = None,
    ):
        super().__init__()
        if obs_mode not in ("flat", "structured"):
            raise ValueError(f"obs_mode must be 'flat' or 'structured', got {obs_mode!r}")
        # "flat": 24D tensor (sum-pooled peers; used by heuristic baseline & legacy tests)
        # "structured": dict with per-teammate features for DeepSets policies (Milestone 2)
        self.obs_mode = obs_mode
        self.n_agents = n_agents
        self.noise_sigma = noise_sigma
        self.max_steps = max_steps
        self.success_pos_tol = success_pos_tol
        self.success_rot_tol = success_rot_tol
        self.progress_weight = progress_weight
        self.alignment_weight = alignment_weight
        self.contact_bonus = contact_bonus
        self.effort_penalty_weight = effort_penalty_weight
        self.success_bonus = success_bonus
        self.wall_collision_penalty = wall_collision_penalty
        # Contact bonus gating: when True, the contact bonus is paid only on steps where the
        # couch got at least `contact_progress_eps` metres closer to the goal (prevents the
        # "hug the couch / nudge it sideways" reward hack seen in mappo_ladder_s0).
        self.gate_contact_on_progress = gate_contact_on_progress
        self.contact_progress_eps = contact_progress_eps
        # "Get behind the couch" shaping (per agent, potential-based): rewards each agent for moving to the
        # side of the couch facing away from the goal, where pushing moves it toward the goal. v5 diagnosis:
        # stalls happened with agents on the goal side / sides of the couch, never both behind it.
        self.position_weight = position_weight
        # Spawn curriculum: with probability spawn_behind_prob an episode starts with all agents placed
        # behind the couch (spawn_behind_dist m from its centre, opposite the goal, spread laterally by
        # +/- spawn_behind_spread m). Intended for the open-floor layout (L1); 0.0 = original ring spawn.
        self.spawn_behind_prob = spawn_behind_prob
        self.spawn_behind_dist = spawn_behind_dist
        self.spawn_behind_spread = spawn_behind_spread
        self.prev_pos_potential: Optional[torch.Tensor] = None
        # Near-goal rotation boost: the rotation reward's weight grows linearly from alignment_weight at
        # near_goal_radius to alignment_weight * (1 + near_goal_rot_boost) at the goal. Implemented as a potential
        # Phi = -alignment_weight * rot_err * (1 + boost * clamp(1 - dist / radius, 0, 1)), so it can't be farmed by
        # cycling in and out of the radius. 0.0 = original rotation reward exactly.
        self.near_goal_rot_boost = near_goal_rot_boost
        self.near_goal_radius = near_goal_radius
        # Rotation curriculum: if set (radians), the goal angle is resampled as couch angle + U(-range, +range), so
        # the couch never needs to turn more than `range`. None = the layout's own goal angle (L1/L2: uniform +/-180 deg).
        self.goal_rot_range = goal_rot_range
        # Per-step contact cache (agent-couch and couch-wall overlaps), filled lazily once per
        # step and invalidated in post_step / reset_world_at. See _agent_couch_contacts().
        self._contact_cache: Optional[torch.Tensor] = None
        self._couch_wall_cache: Optional[torch.Tensor] = None
        self._contact_key: Optional[torch.Tensor] = None

        # Default body design if not provided
        self.body_design = body_design or BodyDesign(
            width=0.4,
            length=0.4,
            mass=5.0,
            push_force=30.0,
            grippy_faces=(1.0, 1.0, 1.0, 1.0),
            sensing_range=2.5,
        )
        self.layout_config = layout_config or LayoutConfig()
        if couch_mass is not None:
            # Optional override (e.g. a lighter couch for early curriculum); LayoutConfig default stays 40 kg
            self.layout_config = dataclasses.replace(self.layout_config, couch_mass=float(couch_mass))
        if shape_aware_spawn:
            # Agents spawn just outside the couch (no start-up overlap); see LayoutConfig.spawn_shape_aware
            self.layout_config = dataclasses.replace(
                self.layout_config, spawn_shape_aware=True,
                spawn_agent_radius=min(self.body_design.width, self.body_design.length) / 2.0)
        if layout is not None:
            self.layout = layout
        elif layout_level is not None:
            self.layout = get_layout(level=layout_level, config=self.layout_config)
        else:
            self.layout = get_layout(level=self.layout_config.level, config=self.layout_config)
        self.obstacles: List[Landmark] = []

        # Swarm validation and specification (audited for multi-agent teams)
        if self.n_agents >= 2:
            self.swarm_spec = CreatureFactory.create_swarm(self.body_design, self.n_agents)
            is_valid, msg = CreatureFactory.audit_swarm_homogeneity(self.swarm_spec)
            if not is_valid:
                raise ValueError(f"Swarm homogeneity audit failed: {msg}")
        else:
            # Single-agent setup used strictly for single-agent physics ablation tests
            self.swarm_spec = [
                {
                    "body": self.body_design.to_dict(),
                    "fingerprint": self.body_design.compute_sha256(),
                    "shape": "box",
                    "width": self.body_design.width,
                    "length": self.body_design.length,
                    "mass": self.body_design.mass,
                    "u_range": self.body_design.push_force,
                }
            ]

        # State tracking tensors (initialized in make_world)
        self.step_count: Optional[torch.Tensor] = None
        self.prev_dist: Optional[torch.Tensor] = None
        self.prev_rot_err: Optional[torch.Tensor] = None
        self.action_tracker: Optional[ActionTracker] = None

    def make_world(self, batch_dim: int, device: torch.device, **kwargs) -> World:
        """Constructs the vectorized 2D multi-body world in PyTorch."""
        self.batch_dim = batch_dim
        self.device = device

        semidim_x = self.layout_config.arena_width / 2.0
        semidim_y = self.layout_config.arena_length / 2.0

        world = World(
            batch_dim=batch_dim,
            device=device,
            dt=0.05,
            substeps=10,
            x_semidim=semidim_x,
            y_semidim=semidim_y,
            linear_friction=0.0,
            angular_friction=0.0,
        )

        # 1. Target Goal Landmark (non-collidable visual target)
        self.goal = Landmark(
            name="goal_target",
            shape=Sphere(radius=0.25),
            collide=False,
            movable=False,
            rotatable=False,
            color=Color.GREEN,
        )
        world.add_landmark(self.goal)

        # Static Obstacle Landmarks from procedural layout
        self.obstacles.clear()
        for obs_dict in self.layout.get_obstacles():
            obs_landmark = Landmark(
                name=obs_dict["name"],
                shape=Box(
                    length=obs_dict["length"],
                    width=obs_dict["width"],
                ),
                collide=True,
                movable=False,
                rotatable=False,
                color=Color.GRAY,
            )
            world.add_landmark(obs_landmark)
            self.obstacles.append(obs_landmark)

        # 2. The Couch (The heavy transport load)
        self.couch = Landmark(
            name="couch",
            shape=Box(
                length=self.layout_config.couch_length,
                width=self.layout_config.couch_width,
            ),
            collide=True,
            movable=True,
            rotatable=True,
            mass=self.layout_config.couch_mass,
            linear_friction=self.layout_config.floor_friction,
            angular_friction=self.layout_config.floor_friction,
            color=Color.RED,
        )
        world.add_landmark(self.couch)

        # 3. Homogeneous Creature Agents
        # Creature collision radius is derived from body design dimensions
        agent_radius = min(self.body_design.width, self.body_design.length) / 2.0
        for i in range(self.n_agents):
            agent = Agent(
                name=f"agent_{i}",
                shape=Sphere(radius=agent_radius),
                collide=True,
                movable=True,
                rotatable=True,
                mass=self.body_design.mass,
                u_range=1.0,
                dynamics=PlanarThrustDynamics(),
                linear_friction=0.05,
                angular_friction=0.05,
                color=Color.BLUE,
            )
            agent.push_force = self.body_design.push_force
            agent.prev_action = torch.zeros(batch_dim, 2, device=device)
            agent.sensing_range = self.body_design.sensing_range
            world.add_agent(agent)

        # Tracking tensors and action category tracker
        self.step_count = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.prev_dist = torch.zeros(batch_dim, device=device)
        self.prev_rot_err = torch.zeros(batch_dim, device=device)
        self.target_rot = torch.zeros(batch_dim, 1, device=device)
        self.prev_pos_potential = torch.zeros(batch_dim, self.n_agents, device=device)
        self.action_tracker = ActionTracker(batch_dim=batch_dim, dt=world.dt, device=device)

        return world

    def reset_world_at(self, env_index: Optional[int] = None) -> None:
        """Resets the environment state across parallel batch dimensions."""
        self._invalidate_contact_cache()
        b_dim = self.batch_dim if env_index is None else 1
        dev = self.device

        # Sample goal and couch poses via layout generator
        pos_goal, rot_goal = self.layout.sample_goal_pose(b_dim, dev)
        pos_couch, rot_couch = self.layout.sample_couch_pose(pos_goal, b_dim, dev)
        if self.goal_rot_range is not None:
            offset = (torch.rand_like(rot_couch) * 2.0 - 1.0) * self.goal_rot_range
            rot_goal = (rot_couch + offset + math.pi) % (2 * math.pi) - math.pi
        pos_agents, rot_agents = self.layout.sample_agent_poses(
            pos_couch, self.n_agents, b_dim, dev, rot_couch=rot_couch
        )
        if self.spawn_behind_prob > 0.0:
            pos_agents, rot_agents = self._maybe_spawn_behind(pos_goal, pos_couch, pos_agents, rot_agents)

        if env_index is None:
            self.goal.set_pos(pos_goal, batch_index=None)
            self.target_rot = rot_goal

            # Position static obstacle landmarks
            for obs_landmark, obs_dict in zip(self.obstacles, self.layout.get_obstacles()):
                pos_obs = torch.tensor([[obs_dict["x"], obs_dict["y"]]], device=dev).expand(b_dim, 2)
                rot_obs = torch.tensor([[obs_dict.get("rot", 0.0)]], device=dev).expand(b_dim, 1)
                obs_landmark.set_pos(pos_obs, batch_index=None)
                obs_landmark.set_rot(rot_obs, batch_index=None)

            self.couch.set_pos(pos_couch, batch_index=None)
            self.couch.set_rot(rot_couch, batch_index=None)
            self.couch.state.vel.zero_()
            self.couch.state.ang_vel.zero_()

            for i, agent in enumerate(self.world.agents):
                agent.set_pos(pos_agents[:, i], batch_index=None)
                agent.set_rot(rot_agents[:, i], batch_index=None)
                agent.state.vel.zero_()
                agent.state.ang_vel.zero_()
                agent.prev_action.zero_()

            self.step_count.zero_()
            self.prev_dist = torch.linalg.vector_norm(pos_couch - pos_goal, dim=-1)
            self.prev_rot_err = self._compute_angular_error(rot_couch, self.target_rot)
            if self.action_tracker is not None:
                self.action_tracker.reset_at(None)
            self.prev_pos_potential = self._position_potential()
        else:
            self.goal.set_pos(pos_goal[0], batch_index=env_index)
            self.target_rot[env_index] = rot_goal[0]

            for obs_landmark, obs_dict in zip(self.obstacles, self.layout.get_obstacles()):
                pos_obs = torch.tensor([obs_dict["x"], obs_dict["y"]], device=dev)
                rot_obs = torch.tensor([obs_dict.get("rot", 0.0)], device=dev)
                obs_landmark.set_pos(pos_obs, batch_index=env_index)
                obs_landmark.set_rot(rot_obs, batch_index=env_index)

            self.couch.set_pos(pos_couch[0], batch_index=env_index)
            self.couch.set_rot(rot_couch[0], batch_index=env_index)
            self.couch.state.vel[env_index].zero_()
            self.couch.state.ang_vel[env_index].zero_()

            for i, agent in enumerate(self.world.agents):
                agent.set_pos(pos_agents[0, i], batch_index=env_index)
                agent.set_rot(rot_agents[0, i], batch_index=env_index)
                agent.state.vel[env_index].zero_()
                agent.state.ang_vel[env_index].zero_()
                agent.prev_action[env_index].zero_()

            self.step_count[env_index] = 0
            self.prev_dist[env_index] = torch.linalg.vector_norm(pos_couch[0] - pos_goal[0])
            self.prev_rot_err[env_index] = self._compute_angular_error(rot_couch[0:1], rot_goal[0:1])[0]
            if self.action_tracker is not None:
                self.action_tracker.reset_at(env_index)
            self.prev_pos_potential[env_index] = self._position_potential()[env_index]

    def process_action(self, agent: Agent) -> None:
        """Processes agent 2D continuous action [fx, fy] in [-1, 1] body frame into world force."""
        raw_u = agent.action.u
        if raw_u is None:
            return

        # Clamped physical action in [-1, 1]
        clamped_action = torch.clamp(raw_u[:, :2], -1.0, 1.0)
        agent.prev_action = clamped_action.clone()

        # Scale action by creature maximum push force F_max
        force_body = clamped_action * agent.push_force

        # Rotate body-frame force into world coordinates using agent heading
        theta = agent.state.rot.squeeze(-1)
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)

        f_world_x = cos_t * force_body[:, 0] - sin_t * force_body[:, 1]
        f_world_y = sin_t * force_body[:, 0] + cos_t * force_body[:, 1]
        force_world = torch.stack([f_world_x, f_world_y], dim=-1)

        agent.state.force = force_world

    def observation(self, agent: Agent) -> torch.Tensor:
        """Constructs the strictly local, decentralized, permutation-invariant observation vector.
        
        Observation Layout (24D):
          - Ego-State (6D): [v_ego_x, v_ego_y, omega, prev_action_x, prev_action_y, speed]
          - Relative Couch Perception (8D): [delta_p_couch, sin_dtheta, cos_dtheta, delta_v_couch, contact_normal]
          - Relative Goal Guidance (4D): [delta_p_goal, sin_dtheta_goal, cos_dtheta_goal]
          - Permutation-Invariant Neighbor Set (4D): Sum-pooled relative peer features [delta_p_peer, delta_v_peer]
          - Private Stochastic Noise (2D): [xi_x, xi_y] ~ N(0, sigma^2)
        """
        batch_dim = self.world.batch_dim
        p_agent = agent.state.pos
        v_agent = agent.state.vel
        rot_agent = agent.state.rot.squeeze(-1)

        cos_a = torch.cos(rot_agent)
        sin_a = torch.sin(rot_agent)

        def to_body_frame(vec: torch.Tensor) -> torch.Tensor:
            """Projects a 2D world vector into agent's local ego-centric frame: R(theta)^T * vec."""
            vx = cos_a * vec[:, 0] + sin_a * vec[:, 1]
            vy = -sin_a * vec[:, 0] + cos_a * vec[:, 1]
            return torch.stack([vx, vy], dim=-1)

        # 1. Ego Dynamics (6D)
        v_ego = to_body_frame(v_agent)
        omega = agent.state.ang_vel
        prev_act = agent.prev_action
        speed = torch.linalg.vector_norm(v_agent, dim=-1, keepdim=True)
        ego_state = torch.cat([v_ego, omega, prev_act, speed], dim=-1)  # 6D

        # 2. Relative Couch Perception (8D)
        p_couch = self.couch.state.pos
        v_couch = self.couch.state.vel
        rot_couch = self.couch.state.rot.squeeze(-1)

        rel_p_couch = p_couch - p_agent
        dist_couch = torch.linalg.vector_norm(rel_p_couch, dim=-1, keepdim=True)
        rel_p_couch_ego = to_body_frame(rel_p_couch)

        rel_theta_couch = rot_couch - rot_agent
        sin_tc = torch.sin(rel_theta_couch).unsqueeze(-1)
        cos_tc = torch.cos(rel_theta_couch).unsqueeze(-1)

        rel_v_couch = to_body_frame(v_couch - v_agent)

        # Contact normal calculation
        is_contact = self._agent_couch_contacts()[:, self.world.agents.index(agent)]
        contact_normal = torch.where(
            is_contact.unsqueeze(-1),
            -rel_p_couch_ego / torch.clamp(dist_couch, min=1e-6),
            torch.zeros_like(rel_p_couch_ego),
        )

        couch_raw = torch.cat([rel_p_couch_ego, sin_tc, cos_tc, rel_v_couch, contact_normal], dim=-1)
        # Apply local sensing fog-of-war cutoff: if beyond r_sense, zero out couch perception
        in_range_couch = (dist_couch <= agent.sensing_range).expand_as(couch_raw)
        couch_perception = torch.where(in_range_couch, couch_raw, torch.zeros_like(couch_raw))  # 8D

        # 3. Relative Goal Perception (4D)
        p_goal = self.goal.state.pos
        rel_p_goal = to_body_frame(p_goal - p_agent)
        rel_theta_goal = self.target_rot.squeeze(-1) - rot_agent
        sin_tg = torch.sin(rel_theta_goal).unsqueeze(-1)
        cos_tg = torch.cos(rel_theta_goal).unsqueeze(-1)
        goal_perception = torch.cat([rel_p_goal, sin_tg, cos_tg], dim=-1)  # 4D

        # 4. Permutation-Invariant Teammate Neighborhood (4D)
        neighbor_features_sum = torch.zeros(batch_dim, 4, device=self.device)
        peer_feat_list: List[torch.Tensor] = []
        peer_mask_list: List[torch.Tensor] = []
        peer_dist_list: List[torch.Tensor] = []
        for other_agent in self.world.agents:
            if other_agent is agent:
                continue
            rel_p_peer = other_agent.state.pos - p_agent
            dist_peer = torch.linalg.vector_norm(rel_p_peer, dim=-1, keepdim=True)
            in_range = (dist_peer <= agent.sensing_range).expand(batch_dim, 4)

            rel_p_peer_ego = to_body_frame(rel_p_peer)
            rel_v_peer_ego = to_body_frame(other_agent.state.vel - v_agent)
            peer_feat = torch.cat([rel_p_peer_ego, rel_v_peer_ego], dim=-1)
            masked_feat = torch.where(in_range, peer_feat, torch.zeros_like(peer_feat))

            # Sum pooling across visible peers (DeepSets permutation-invariant aggregation)
            neighbor_features_sum += masked_feat
            peer_feat_list.append(masked_feat)
            peer_mask_list.append(in_range[:, 0])
            peer_dist_list.append(dist_peer.squeeze(-1))

        # 5. Private Stochastic Tie-Breaker Noise (2D)
        if self.noise_sigma > 0:
            private_noise = torch.randn(batch_dim, 2, device=self.device) * self.noise_sigma
        else:
            private_noise = torch.zeros(batch_dim, 2, device=self.device)

        if self.obs_mode == "structured":
            # Per-teammate set, sorted by distance so array order carries no agent identity.
            k = len(peer_feat_list)
            if k > 0:
                feats = torch.stack(peer_feat_list, dim=1)          # (B, K, 4)
                mask = torch.stack(peer_mask_list, dim=1)           # (B, K)
                dists = torch.stack(peer_dist_list, dim=1)          # (B, K)
                order = torch.argsort(dists, dim=1)
                feats = torch.gather(feats, 1, order.unsqueeze(-1).expand(-1, -1, 4))
                mask = torch.gather(mask, 1, order)
            else:
                feats = torch.zeros(batch_dim, 0, 4, device=self.device)
                mask = torch.zeros(batch_dim, 0, dtype=torch.bool, device=self.device)
            obs_flat = torch.cat(
                [ego_state, couch_perception, goal_perception, private_noise], dim=-1
            )  # 6 + 8 + 4 + 2 = 20D
            flat24 = torch.cat(
                [ego_state, couch_perception, goal_perception, neighbor_features_sum, private_noise],
                dim=-1,
            )
            return {
                "obs_flat": obs_flat,
                "peer_feats": feats,
                "peer_mask": mask,
                "flat24": flat24,
            }

        # Concatenate all components (Total: 6 + 8 + 4 + 4 + 2 = 24D)
        obs = torch.cat(
            [ego_state, couch_perception, goal_perception, neighbor_features_sum, private_noise],
            dim=-1,
        )
        return obs

    def reward(self, agent: Agent) -> torch.Tensor:
        """Calculates team shared reward and individual actuator penalties."""
        is_first = (agent == self.world.agents[0])

        if is_first:
            p_couch = self.couch.state.pos
            p_goal = self.goal.state.pos
            rot_couch = self.couch.state.rot
            current_dist = torch.linalg.vector_norm(p_couch - p_goal, dim=-1)
            current_rot_err = self._compute_angular_error(rot_couch, self.target_rot)

            # 1. Potential-based distance progress reward
            dist_delta = self.prev_dist - current_dist          # > 0 when the couch got closer
            r_progress = self.progress_weight * dist_delta
            self.prev_dist = current_dist.clone()

            # 2. Rotational alignment progress reward
            if self.near_goal_rot_boost > 0.0:
                prev_dist_old = current_dist + dist_delta
                r_alignment = (self._rot_potential(current_rot_err, current_dist)
                               - self._rot_potential(self.prev_rot_err, prev_dist_old))
            else:
                r_alignment = self.alignment_weight * (self.prev_rot_err - current_rot_err)
            self.prev_rot_err = current_rot_err.clone()

            # 3. Couch contact bonus (encourages physical adhesion to load)
            contact_counts = self._agent_couch_contacts().float().sum(dim=-1)
            r_contact = self.contact_bonus * (contact_counts / self.n_agents)
            if self.gate_contact_on_progress:
                # Pay the bonus only while the couch is actually moving toward the goal
                moved_closer = (dist_delta > self.contact_progress_eps).float()
                r_contact = r_contact * moved_closer

            # 4. Wall collision penalty
            wall_contacts = self._couch_wall_contacts().float().sum(dim=-1)
            r_wall = -self.wall_collision_penalty * wall_contacts

            # 5. Terminal success bonus
            is_success = (current_dist <= self.success_pos_tol) & (current_rot_err <= self.success_rot_tol)
            r_terminal = torch.where(is_success, self.success_bonus, 0.0)

            # Base shared team reward
            self._shared_reward = r_progress + r_alignment + r_contact + r_wall + r_terminal
            self.step_count += 1

        # 5. Energy effort penalty per agent
        effort = torch.sum(agent.prev_action ** 2, dim=-1)
        r_effort = -self.effort_penalty_weight * effort

        # 6. Per-agent "get behind the couch" potential shaping
        r_position = 0.0
        if self.position_weight > 0.0:
            i = self.world.agents.index(agent)
            pot = self._position_potential()[:, i]
            r_position = self.position_weight * (pot - self.prev_pos_potential[:, i])
            self.prev_pos_potential[:, i] = pot

        return self._shared_reward + r_effort + r_position

    def post_step(self) -> None:
        """Invoked by VMAS environment immediately following world.step()."""
        self._invalidate_contact_cache()   # world just stepped: positions changed
        if self.action_tracker is not None:
            self.action_tracker.update(self.couch, self.world.agents, self.world,
                                       contacts=self._agent_couch_contacts())

    def done(self) -> torch.Tensor:
        """Termination condition: success tolerance achieved or step count reaches max_steps."""
        p_couch = self.couch.state.pos
        p_goal = self.goal.state.pos
        rot_couch = self.couch.state.rot
        current_dist = torch.linalg.vector_norm(p_couch - p_goal, dim=-1)
        current_rot_err = self._compute_angular_error(rot_couch, self.target_rot)

        is_success = (current_dist <= self.success_pos_tol) & (current_rot_err <= self.success_rot_tol)
        is_timeout = self.step_count >= self.max_steps
        return is_success | is_timeout

    def info(self, agent: Agent) -> Dict[str, torch.Tensor]:
        """Diagnostic metrics per environment step."""
        p_couch = self.couch.state.pos
        p_goal = self.goal.state.pos
        rot_couch = self.couch.state.rot
        dist = torch.linalg.vector_norm(p_couch - p_goal, dim=-1)
        rot_err = self._compute_angular_error(rot_couch, self.target_rot)
        is_success = (dist <= self.success_pos_tol) & (rot_err <= self.success_rot_tol)
        is_contact = self._agent_couch_contacts()[:, self.world.agents.index(agent)]
        couch_wall_contact = self._couch_wall_contacts().any(dim=-1)

        # terminated = genuine task completion (no bootstrapping);
        # truncated = time limit hit without success (bootstrap V(s') in GAE).
        truncated = (self.step_count >= self.max_steps) & (~is_success)

        info_dict = {
            "dist_to_goal": dist,
            "rot_err_to_goal": rot_err,
            "success": is_success,
            "terminated": is_success,
            "truncated": truncated,
            "in_contact": is_contact,
            "couch_wall_contact": couch_wall_contact,
            "couch_vel": torch.linalg.vector_norm(self.couch.state.vel, dim=-1),
            "couch_ang_vel": torch.abs(self.couch.state.ang_vel.squeeze(-1)),
        }
        if self.action_tracker is not None:
            info_dict.update(self.action_tracker.get_metrics())
        return info_dict

    def _rot_potential(self, rot_err: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
        near = (1.0 - dist / self.near_goal_radius).clamp(0.0, 1.0)
        return -self.alignment_weight * rot_err * (1.0 + self.near_goal_rot_boost * near)

    # ------------------------------------------------------------ positioning helpers
    def _position_potential(self) -> torch.Tensor:
        """[B, n_agents] potential, higher = better pushing position.
        behind = cos(angle between agent->couch and couch->goal): +1 directly behind the couch, -1 between couch
        and goal. Minus the distance beyond 0.9 m from the couch centre, so standing far away doesn't count."""
        cp = self.couch.state.pos
        g = self.goal.state.pos - cp
        gdir = g / torch.linalg.vector_norm(g, dim=-1, keepdim=True).clamp(min=1e-6)
        rel = torch.stack([a.state.pos for a in self.world.agents], dim=1) - cp.unsqueeze(1)   # [B, N, 2]
        d = torch.linalg.vector_norm(rel, dim=-1).clamp(min=1e-6)
        behind = (-rel / d.unsqueeze(-1) * gdir.unsqueeze(1)).sum(-1)
        return behind - (d - 0.9).clamp(min=0.0)

    def _maybe_spawn_behind(self, pos_goal, pos_couch, pos_agents, rot_agents):
        """Replaces ring spawns with 'behind the couch' spawns in a random subset of episodes."""
        b = pos_couch.shape[0]
        g = pos_goal - pos_couch
        gdir = g / torch.linalg.vector_norm(g, dim=-1, keepdim=True).clamp(min=1e-6)
        perp = torch.stack([-gdir[:, 1], gdir[:, 0]], dim=-1)
        lateral = torch.linspace(-self.spawn_behind_spread, self.spawn_behind_spread, self.n_agents, device=pos_couch.device)
        if self.n_agents == 1:
            lateral = torch.zeros(1, device=pos_couch.device)
        behind = (pos_couch - gdir * self.spawn_behind_dist).unsqueeze(1) + perp.unsqueeze(1) * lateral.view(1, -1, 1)
        heading = torch.atan2(pos_couch[:, 1].unsqueeze(1) - behind[..., 1],
                              pos_couch[:, 0].unsqueeze(1) - behind[..., 0]).unsqueeze(-1)
        use = (torch.rand(b, device=pos_couch.device) < self.spawn_behind_prob).view(b, 1, 1)
        return torch.where(use, behind, pos_agents), torch.where(use, heading, rot_agents)

    # ------------------------------------------------------------ per-step contact cache
    def _invalidate_contact_cache(self) -> None:
        self._contact_cache = None
        self._couch_wall_cache = None
        self._contact_key = None

    def _pose_key(self) -> torch.Tensor:
        """Snapshot of couch + agent poses. The cache is reused only while this is unchanged, so
        poses edited outside a step (tests, manual set_pos) can never serve stale contacts."""
        parts = [self.couch.state.pos, self.couch.state.rot]
        for a in self.world.agents:
            parts += [a.state.pos, a.state.rot]
        return torch.cat(parts, dim=-1)

    def _refresh_contact_cache(self) -> None:
        key = self._pose_key()
        if self._contact_cache is not None and self._contact_key is not None and torch.equal(key, self._contact_key):
            return
        self._contact_key = key.clone()
        self._contact_cache = torch.stack(
            [self.world.is_overlapping(a, self.couch) for a in self.world.agents], dim=-1)
        if self.obstacles:
            self._couch_wall_cache = torch.stack(
                [self.world.is_overlapping(self.couch, o) for o in self.obstacles], dim=-1)
        else:
            self._couch_wall_cache = torch.zeros(self.batch_dim, 0, dtype=torch.bool, device=self.device)

    def _agent_couch_contacts(self) -> torch.Tensor:
        """[B, n_agents] bool. Computed once per step instead of once per agent per call site."""
        self._refresh_contact_cache()
        return self._contact_cache

    def _couch_wall_contacts(self) -> torch.Tensor:
        """[B, n_obstacles] bool (shape [B, 0] on open-floor layouts)."""
        self._refresh_contact_cache()
        return self._couch_wall_cache

    @staticmethod
    def _compute_angular_error(rot1: torch.Tensor, rot2: torch.Tensor) -> torch.Tensor:
        """Computes shortest geodesic angular difference in [0, pi] on SO(2)."""
        diff = (rot1.squeeze(-1) - rot2.squeeze(-1) + math.pi) % (2 * math.pi) - math.pi
        return torch.abs(diff)
