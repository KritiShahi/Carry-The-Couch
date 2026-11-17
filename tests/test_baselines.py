"""Automated Verification Suite for Decentralized Baseline Controller."""
import unittest
import torch

from src.env.wrappers import make_couch_env
from src.baselines.heuristic_baseline import (
    DecentralizedPotentialFieldPolicy,
    HeuristicBaselineController,
)


class TestBaselineController(unittest.TestCase):
    """Verifies potential-field baseline actuation, team coordination, and evaluation harness."""

    def setUp(self):
        self.device = torch.device("cpu")
        self.policy = DecentralizedPotentialFieldPolicy()
        self.controller = HeuristicBaselineController(self.policy)

    def test_01_policy_observation_contract(self):
        """Verifies that act() ingests 24D observations and outputs valid 2D planar forces in [-1, 1]."""
        batch_dim = 16
        # Generate synthetic 24D observation batch
        obs = torch.randn(batch_dim, 24, device=self.device)

        action = self.policy.act(obs, agent_idx=0, num_agents=2)
        self.assertEqual(action.shape, (batch_dim, 2))
        self.assertTrue((action >= -1.0).all())
        self.assertTrue((action <= 1.0).all())
        self.assertFalse(torch.isnan(action).any())

    def test_02_team_action_generation(self):
        """Verifies act_team() scales cleanly across team sizes N in [2, 4, 8]."""
        for n_agents in [2, 4, 8]:
            obs_list = [torch.randn(10, 24, device=self.device) for _ in range(n_agents)]
            actions = self.policy.act_team(obs_list)
            self.assertEqual(len(actions), n_agents)
            for act in actions:
                self.assertEqual(act.shape, (10, 2))
                self.assertTrue((act >= -1.0).all() and (act <= 1.0).all())

    def test_03_closed_loop_progress_on_open_floor(self):
        """Verifies that the closed-loop baseline achieves positive forward progress on Level 1."""
        env = make_couch_env(
            num_envs=32,
            n_agents=2,
            layout_level=1,
            max_steps=120,
            seed=42,
        )
        obs = env.reset()

        init_dist = torch.linalg.vector_norm(
            env.scenario.couch.state.pos - env.scenario.goal.state.pos, dim=-1
        ).clone()

        for _ in range(120):
            actions = self.policy.act_team(obs)
            obs, rewards, dones, infos = env.step(actions)

        final_dist = torch.linalg.vector_norm(
            env.scenario.couch.state.pos - env.scenario.goal.state.pos, dim=-1
        )
        progress = init_dist - final_dist
        mean_progress = progress.mean().item()

        # The closed-loop controller must achieve measurable positive progress toward the goal
        self.assertGreater(
            mean_progress,
            0.05,
            f"Closed-loop baseline must achieve positive forward progress (got {mean_progress:.3f}m)",
        )

    def test_04_evaluator_metrics_contract(self):
        """Verifies that evaluate() returns a fully populated benchmark metrics dictionary."""
        env = make_couch_env(
            num_envs=8,
            n_agents=2,
            layout_level=1,
            max_steps=50,
            seed=123,
        )
        metrics = self.controller.evaluate(env, max_steps=50)

        required_keys = [
            "num_envs",
            "success_rate",
            "mean_initial_dist",
            "mean_final_dist",
            "mean_min_dist",
            "mean_progress",
            "wall_contact_rate",
            "mean_steps_to_goal",
        ]
        for key in required_keys:
            self.assertIn(key, metrics, f"Missing metric key: '{key}'")
            self.assertIsInstance(metrics[key], (float, int))

    def test_05_reproducible_evaluation_determinism(self):
        """Verifies that evaluating with identical seed produces identical progress metrics."""
        env1 = make_couch_env(num_envs=4, n_agents=2, layout_level=1, max_steps=40, seed=777)
        m1 = self.controller.evaluate(env1, max_steps=40)

        env2 = make_couch_env(num_envs=4, n_agents=2, layout_level=1, max_steps=40, seed=777)
        m2 = self.controller.evaluate(env2, max_steps=40)

        self.assertAlmostEqual(
            m1["mean_progress"],
            m2["mean_progress"],
            places=4,
            msg="Deterministic seed must yield identical mean progress",
        )


if __name__ == "__main__":
    unittest.main()
