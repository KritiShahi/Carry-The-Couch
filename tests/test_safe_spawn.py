"""Safe spawn (safe_spawn=True): no start overlaps on any layout up to N=12, and valid starts are left unchanged."""
import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.env.wrappers import make_couch_env  # noqa: E402


def start_positions(level, n, safe, envs=64, seed=3):
    env = make_couch_env(num_envs=envs, n_agents=n, layout_level=level, seed=seed, max_steps=10,
                         obs_mode="structured", couch_mass=20.0, shape_aware_spawn=True, safe_spawn=safe)
    env.reset()
    sc = env.scenario
    return sc, torch.stack([a.state.pos for a in sc.world.agents], 1)


class TestSafeSpawn(unittest.TestCase):
    def test_no_invalid_starts_up_to_12(self):
        for level in range(1, 6):
            for n in (1, 6, 12):
                sc, pos = start_positions(level, n, True)
                ok = sc.layout.spawn_point_ok(pos, sc.couch.state.pos, sc.couch.state.rot)
                self.assertTrue(bool(ok.all()), f"invalid start on L{level} N{n}")
                if n > 1:
                    d = torch.cdist(pos, pos) + torch.eye(n) * 1e9
                    self.assertGreaterEqual(d.min().item(), 2 * sc.world.agents[0].shape.radius,
                                            f"agents overlap on L{level} N{n}")

    def test_valid_starts_unchanged(self):
        """On L1 with 2 agents every original start is valid, so safe spawn must not change anything."""
        _, a = start_positions(1, 2, False)
        _, b = start_positions(1, 2, True)
        self.assertTrue(torch.equal(a, b))


class TestGoalDistanceFix(unittest.TestCase):
    def test_couch_not_next_to_goal(self):
        dists = {}
        for fix in (False, True):
            env = make_couch_env(num_envs=2000, n_agents=2, layout_level=1, seed=11, max_steps=10,
                                 obs_mode="structured", couch_mass=20.0, shape_aware_spawn=True, fix_goal_distance=fix)
            env.reset()
            sc = env.scenario
            dists[fix] = torch.linalg.vector_norm(sc.couch.state.pos - sc.goal.state.pos, dim=-1)
        self.assertGreater((dists[False] < 0.3).float().mean().item(), 0.01)   # the original flaw exists
        self.assertGreater(dists[True].min().item(), 1.0)                       # fixed: never close to the goal


if __name__ == "__main__":
    unittest.main()
