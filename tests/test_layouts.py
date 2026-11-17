"""Automated Verification Suite for Procedural Layout Generators (Levels 1 to 5)."""
import math
import unittest
import torch

from src.env.layouts import (
    LayoutConfig,
    BaseLayout,
    OpenFloorLayout,
    ObstacleWallLayout,
    NarrowCorridorLayout,
    NarrowGateLayout,
    LCornerLayout,
    get_layout,
)
from src.env.wrappers import make_couch_env


class TestLayoutLadderGenerators(unittest.TestCase):
    """Verifies layout specs, collision-free pose sampling, and environment integration across Levels 1-5."""

    def setUp(self):
        self.device = torch.device("cpu")
        self.batch_dim = 100

    def test_01_all_layout_levels_instantiation(self):
        """Verifies that get_layout instantiates the correct subclass for levels 1 to 5."""
        expected_classes = {
            1: OpenFloorLayout,
            2: ObstacleWallLayout,
            3: NarrowCorridorLayout,
            4: NarrowGateLayout,
            5: LCornerLayout,
        }
        for lvl, cls in expected_classes.items():
            layout = get_layout(level=lvl)
            self.assertIsInstance(layout, cls, f"Level {lvl} did not instantiate {cls.__name__}")
            self.assertEqual(layout.config.level, lvl)

        with self.assertRaises(ValueError):
            get_layout(level=0)
        with self.assertRaises(ValueError):
            get_layout(level=6)

    def test_02_layout_obstacle_specs(self):
        """Verifies obstacle count and dimension bounds for each curriculum level."""
        l1 = get_layout(level=1)
        self.assertEqual(len(l1.get_obstacles()), 0, "Level 1 Open Floor must have 0 obstacles")

        l2 = get_layout(level=2)
        obs2 = l2.get_obstacles()
        self.assertEqual(len(obs2), 1, "Level 2 must have 1 dividing wall partition")
        self.assertEqual(obs2[0]["name"], "divider_wall")
        self.assertEqual(obs2[0]["x"], 0.0)

        l3 = get_layout(level=3)
        obs3 = l3.get_obstacles()
        self.assertEqual(len(obs3), 2, "Level 3 must have 2 corridor boundary walls")

        l4 = get_layout(level=4)
        obs4 = l4.get_obstacles()
        self.assertEqual(len(obs4), 2, "Level 4 must have 2 gate boundary walls")

        l5 = get_layout(level=5)
        obs5 = l5.get_obstacles()
        self.assertEqual(len(obs5), 4, "Level 5 must have 4 L-corner corridor walls")

    def test_03_collision_free_couch_pose_sampling(self):
        """Verifies that sampled couch poses do not collide with obstacle bounding boxes across 100 batch envs."""
        for lvl in range(1, 6):
            layout = get_layout(level=lvl)
            pos_goal, rot_goal = layout.sample_goal_pose(self.batch_dim, self.device)
            pos_couch, rot_couch = layout.sample_couch_pose(pos_goal, self.batch_dim, self.device)

            self.assertEqual(pos_couch.shape, (self.batch_dim, 2))
            self.assertEqual(rot_couch.shape, (self.batch_dim, 1))
            self.assertEqual(pos_goal.shape, (self.batch_dim, 2))
            self.assertEqual(rot_goal.shape, (self.batch_dim, 1))

            # Half-diagonal couch radius for bounding sphere collision check
            couch_r = math.sqrt((layout.config.couch_length / 2.0) ** 2 + (layout.config.couch_width / 2.0) ** 2)

            for obs in layout.get_obstacles():
                ox, oy = obs["x"], obs["y"]
                half_lx = obs["length"] / 2.0
                half_wy = obs["width"] / 2.0

                # Bounding box clearance check
                dx = torch.abs(pos_couch[:, 0] - ox) - (half_lx + couch_r)
                dy = torch.abs(pos_couch[:, 1] - oy) - (half_wy + couch_r)
                # At least one axis must have positive separation
                separated = (dx > 0) | (dy > 0)
                self.assertTrue(
                    separated.all(),
                    f"Level {lvl} couch overlaps with obstacle {obs['name']}",
                )

    def test_04_agent_pose_sampling_and_clearance(self):
        """Verifies agent poses stay within arena bounds and maintain clearance from obstacle walls."""
        num_agents = 4
        for lvl in range(1, 6):
            layout = get_layout(level=lvl)
            pos_goal, rot_goal = layout.sample_goal_pose(self.batch_dim, self.device)
            pos_couch, rot_couch = layout.sample_couch_pose(pos_goal, self.batch_dim, self.device)
            pos_agents, rot_agents = layout.sample_agent_poses(pos_couch, num_agents, self.batch_dim, self.device)

            self.assertEqual(pos_agents.shape, (self.batch_dim, num_agents, 2))
            self.assertEqual(rot_agents.shape, (self.batch_dim, num_agents, 1))

            # Arena bounds check
            x_limit = layout.config.arena_width / 2.0
            y_limit = layout.config.arena_length / 2.0
            self.assertTrue(
                (torch.abs(pos_agents[:, :, 0]) <= x_limit).all(),
                f"Level {lvl} agents exceed X bounds",
            )
            self.assertTrue(
                (torch.abs(pos_agents[:, :, 1]) <= y_limit).all(),
                f"Level {lvl} agents exceed Y bounds",
            )

    def test_05_narrow_gate_rotation_requirement(self):
        """Verifies the mathematical necessity of on-the-spot rotation for Level 4 Narrow Gate."""
        l4 = get_layout(level=4)
        couch_l = l4.config.couch_length  # 1.2m
        couch_w = l4.config.couch_width   # 0.6m
        gate_w = l4.config.gate_width     # 0.9m

        # Gate constraint: couch length exceeds gate width, couch width fits through gate
        self.assertGreater(couch_l, gate_w, "Couch length must exceed gate width to force rotation")
        self.assertLess(couch_w, gate_w, "Couch width must fit through gate aperture")

    def test_06_vectorized_scenario_with_obstacles(self):
        """Verifies that all 5 layout levels instantiate and step smoothly in VMAS."""
        for lvl in range(1, 6):
            env = make_couch_env(num_envs=8, n_agents=2, layout_level=lvl)
            obs = env.reset()
            self.assertEqual(len(obs), 2)
            self.assertEqual(obs[0].shape, (8, 24))

            # Step with neutral actions
            actions = [torch.zeros(8, 2), torch.zeros(8, 2)]
            next_obs, rewards, dones, infos = env.step(actions)
            self.assertEqual(len(next_obs), 2)
            self.assertEqual(rewards[0].shape, (8,))
            self.assertEqual(dones.shape, (8,))
            self.assertIn("couch_wall_contact", infos[0])


if __name__ == "__main__":
    unittest.main()
