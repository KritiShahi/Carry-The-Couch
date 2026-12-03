"""v16 solid walls: with VMAS's default soft contacts the couch and agents were pushed straight through the 0.2 m walls
of L2/L4/L5. solid_walls=True must stop that; the default (off) must leave the original behaviour unchanged."""
import math
import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.env.wrappers import make_couch_env  # noqa: E402

B = 4


def make(level, solid, n=2):
    e = make_couch_env(num_envs=B, n_agents=n, layout_level=level, seed=3, max_steps=1000, obs_mode="structured",
                       couch_mass=20.0, shape_aware_spawn=True, safe_spawn=True, solid_walls=solid)
    e.reset()
    return e


def place(e, couch_xy, couch_rot, agents_xy):
    sc = e.scenario
    sc.couch.set_pos(torch.tensor(couch_xy, dtype=torch.float32).expand(B, 2).clone(), batch_index=None)
    sc.couch.set_rot(torch.full((B, 1), float(couch_rot)), batch_index=None)
    sc.couch.set_vel(torch.zeros(B, 2), batch_index=None)
    sc.couch.set_ang_vel(torch.zeros(B, 1), batch_index=None)
    for a, xy in zip(sc.world.agents, agents_xy):
        a.set_pos(torch.tensor(xy, dtype=torch.float32).expand(B, 2).clone(), batch_index=None)
        a.set_rot(torch.zeros(B, 1), batch_index=None)          # body frame = world frame
        a.set_vel(torch.zeros(B, 2), batch_index=None)


def push(e, direction, steps):
    """Every agent thrusts at full force in a fixed world direction; returns the couch x/y trace."""
    xs = []
    for _ in range(steps):
        acts = [torch.tensor(direction, dtype=torch.float32).expand(B, 2).clone() for _ in e.scenario.world.agents]
        e.step(acts)
        xs.append(e.scenario.couch.state.pos.clone())
    return torch.stack(xs)


class TestSolidWalls(unittest.TestCase):
    def test_off_by_default(self):
        e = make_couch_env(num_envs=2, n_agents=2, layout_level=2, seed=0, obs_mode="structured")
        self.assertFalse(e.scenario.solid_walls)

    def test_soft_walls_leak_documented(self):
        """Regression record of the bug: with soft walls two agents push the couch through the L2 divider."""
        e = make(2, solid=False)
        place(e, (-1.0, 0.0), 0.0, [(-1.85, 0.15), (-1.85, -0.15)])
        tr = push(e, (1.0, 0.0), 400)
        self.assertGreater(float(tr[..., 0].max()), -0.6)          # couch face got past the wall face at x = -0.1

    def test_couch_blocked_by_l2_divider(self):
        e = make(2, solid=True)
        place(e, (-1.0, 0.0), 0.0, [(-1.85, 0.15), (-1.85, -0.15)])
        tr = push(e, (1.0, 0.0), 400)
        # couch front face (centre + 0.6) must stay behind the wall face at x = -0.1 (1 mm skin allowed)
        self.assertLessEqual(float(tr[..., 0].max()), -0.7 + 2e-3)

    def test_crosswise_couch_cannot_pass_gate(self):
        """L4: the couch turned 90 deg (1.2 m across) must not pass the 0.9 m gate."""
        e = make(4, solid=True)
        place(e, (-0.9, 0.0), math.pi / 2, [(-1.5, 0.3), (-1.5, -0.3)])
        tr = push(e, (1.0, 0.0), 400)
        self.assertLess(float(tr[..., 0].max()), -0.35)   # crosswise half-depth 0.3 + wall half-thickness 0.1

    def test_lengthwise_couch_passes_gate(self):
        e = make(4, solid=True)
        place(e, (-1.2, 0.0), 0.0, [(-2.0, 0.12), (-2.0, -0.12)])
        tr = push(e, (1.0, 0.0), 500)
        self.assertGreater(float(tr[..., 0].max()), 0.7)

    def test_agent_cannot_enter_wall(self):
        e = make(2, solid=True)
        place(e, (-2.0, 2.0), 0.0, [(-0.6, 0.5), (-0.6, -0.5)])
        for _ in range(150):
            e.step([torch.tensor([1.0, 0.0]).expand(B, 2).clone() for _ in range(2)])
            for a in e.scenario.world.agents:
                # wall face at x = -0.1; agent radius 0.2
                self.assertLessEqual(float(a.state.pos[:, 0].max()), -0.3 + 2e-3)

    def test_couch_stays_inside_arena(self):
        e = make(1, solid=True)
        place(e, (2.0, 0.0), 0.0, [(1.2, 0.15), (1.2, -0.15)])
        tr = push(e, (1.0, 0.0), 300)
        self.assertLessEqual(float(tr[..., 0].max()), 3.0 - 0.6 + 1e-4)


if __name__ == "__main__":
    unittest.main()
