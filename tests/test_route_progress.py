"""v16 route progress: progress is paid along the shortest path for the couch centre around the walls instead of the
straight line (which on L2 pointed through the divider). Off by default; identical to the original wherever the
straight line is clear (open floor)."""
import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.env.wrappers import make_couch_env  # noqa: E402

KW = dict(obs_mode="structured", couch_mass=20.0, shape_aware_spawn=True, safe_spawn=True, position_weight=1.0,
          solid_walls=True)


def make(level, envs=8, **kw):
    e = make_couch_env(num_envs=envs, n_agents=2, layout_level=level, seed=4, max_steps=200, **{**KW, **kw})
    e.reset()
    return e


def R(sc, c, g):
    return sc._route(torch.tensor([c], dtype=torch.float32), torch.tensor([g], dtype=torch.float32))


class TestRouteProgress(unittest.TestCase):
    def test_off_by_default(self):
        e = make_couch_env(num_envs=2, n_agents=2, layout_level=2, seed=0, obs_mode="structured")
        self.assertFalse(e.scenario.route_progress)

    def test_open_floor_rewards_unchanged(self):
        """L1 has no walls: route = straight line, so every reward is identical with the option on or off."""
        torch.manual_seed(0)
        acts = [[torch.rand(8, 2) * 2 - 1 for _ in range(2)] for _ in range(60)]
        out = []
        for on in (False, True):
            e = make(1, route_progress=on)
            rs = []
            for a in acts:
                _, r, _, _ = e.step([x.clone() for x in a])
                rs.append(torch.stack(r))
            out.append(torch.stack(rs))
        self.assertTrue(torch.allclose(out[0], out[1], atol=1e-6))

    def test_l2_route_goes_round_the_divider(self):
        sc = make(2, route_progress=True).scenario
        L, nxt = R(sc, (-1.6, 0.0), (1.8, 0.0))
        # widened divider: |x| <= 0.4, |y| <= 1.8 -> path via (-0.42, +-1.82) and (0.42, +-1.82)
        expect = (1.18 ** 2 + 1.82 ** 2) ** 0.5 + 0.84 + (1.38 ** 2 + 1.82 ** 2) ** 0.5   # start->corner, over, ->goal
        self.assertAlmostEqual(float(L), expect, delta=0.03)
        self.assertAlmostEqual(abs(float(nxt[0, 1])), 1.82, delta=1e-3)
        # pressing the couch onto the divider earns far less than going to its end
        start = float(L)
        self.assertLess(start - float(R(sc, (-0.45, 0.0), (1.8, 0.0))[0]), 0.5)
        self.assertGreater(start - float(R(sc, (-0.42, 1.85), (1.8, 0.0))[0]), 2.0)

    def test_same_side_is_straight(self):
        sc = make(2, route_progress=True).scenario
        L, nxt = R(sc, (1.0, -0.5), (1.8, 0.5))
        self.assertAlmostEqual(float(L), (0.8 ** 2 + 1.0 ** 2) ** 0.5, places=5)
        self.assertTrue(torch.allclose(nxt, torch.tensor([[1.8, 0.5]])))

    def test_route_never_shorter_than_straight_and_finite(self):
        for lv in (2, 3, 4, 5):
            sc = make(lv, envs=256, route_progress=True).scenario
            L, _ = sc._route(sc.couch.state.pos, sc.goal.state.pos)
            d = torch.linalg.vector_norm(sc.couch.state.pos - sc.goal.state.pos, dim=-1)
            self.assertTrue(bool(torch.isfinite(L).all()), lv)
            self.assertTrue(bool((L >= d - 1e-5).all()), lv)

    def test_l5_route_round_the_corner(self):
        sc = make(5, envs=256, route_progress=True).scenario
        L, _ = sc._route(sc.couch.state.pos, sc.goal.state.pos)
        self.assertGreater(float(L.mean()), 4.7)
        self.assertLess(float(L.mean()), 5.3)

    def test_progress_reward_follows_route(self):
        """Moving the couch from the start to the divider's end earns progress_weight x route shortening."""
        e = make(2, envs=1, route_progress=True, progress_weight=10.0, alignment_weight=0.0, contact_bonus=0.0,
                 effort_penalty_weight=0.0, wall_collision_penalty=0.0, position_weight=0.0)
        sc = e.scenario
        g = sc.goal.state.pos.clone()
        r0 = float(sc.prev_route_dist[0])
        sc.couch.set_pos(torch.tensor([[-0.42, 1.85]]), batch_index=None)
        _, r, _, _ = e.step([torch.zeros(1, 2), torch.zeros(1, 2)])
        r1 = float(sc._route(sc.couch.state.pos, g)[0])
        self.assertAlmostEqual(float(r[0]), 10.0 * (r0 - r1), delta=0.05)

    def test_positioning_aims_at_next_corner(self):
        sc = make(2, envs=1, route_progress=True).scenario
        sc.couch.set_pos(torch.tensor([[-1.6, 0.0]]), batch_index=None)
        sc.goal.set_pos(torch.tensor([[1.8, 0.0]]), batch_index=None)
        _, sc._route_next = sc._route(sc.couch.state.pos, sc.goal.state.pos)
        nxt = sc._route_next[0]
        # an agent on the far side of the couch from the next corner scores higher than one on the far side from goal
        d = (nxt - sc.couch.state.pos[0]) / torch.linalg.vector_norm(nxt - sc.couch.state.pos[0])
        sc.world.agents[0].set_pos((sc.couch.state.pos - 0.8 * d).reshape(1, 2), batch_index=None)
        sc.world.agents[1].set_pos(torch.tensor([[-2.4, 0.0]]), batch_index=None)
        pot = sc._position_potential()[0]
        self.assertAlmostEqual(float(pot[0]), 1.0, places=4)
        self.assertLess(float(pot[1]), 0.9)


if __name__ == "__main__":
    unittest.main()
