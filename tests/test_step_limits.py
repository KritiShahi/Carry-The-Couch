"""v16 per-layout episode limits: L2 and L5 (long routes round the obstacle) get 1000 steps when
max_steps_by_level=LONG_ROUTE_MAX_STEPS; everything else is unchanged, and the default is the original limit."""
import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.env.wrappers import LONG_ROUTE_MAX_STEPS, make_couch_env, resolve_max_steps  # noqa: E402
from src.training.evaluate import run_episodes  # noqa: E402


def zero_act(obs, env):
    return [torch.zeros(env.num_envs, 2) for _ in env.scenario.world.agents]


class TestStepLimits(unittest.TestCase):
    def test_resolve(self):
        self.assertEqual(resolve_max_steps(500, 2, LONG_ROUTE_MAX_STEPS), 1000)
        self.assertEqual(resolve_max_steps(800, 5, LONG_ROUTE_MAX_STEPS), 1000)
        self.assertEqual(resolve_max_steps(500, 1, LONG_ROUTE_MAX_STEPS), 500)
        self.assertEqual(resolve_max_steps(500, 4, LONG_ROUTE_MAX_STEPS), 500)
        self.assertEqual(resolve_max_steps(1500, 2, LONG_ROUTE_MAX_STEPS), 1500)   # never shortens
        self.assertEqual(resolve_max_steps(500, 2, {"2": 1000}), 1000)              # JSON string keys
        self.assertEqual(resolve_max_steps(500, 2, None), 500)

    def test_default_unchanged(self):
        for lv in (1, 2, 5):
            e = make_couch_env(num_envs=2, n_agents=2, layout_level=lv, seed=0, max_steps=500, obs_mode="structured")
            self.assertEqual(e.scenario.max_steps, 500)
            self.assertEqual(e.max_steps, 500)

    def test_env_limit_per_layout(self):
        for lv, want in ((1, 500), (2, 1000), (3, 500), (4, 500), (5, 1000)):
            e = make_couch_env(num_envs=2, n_agents=2, layout_level=lv, seed=0, max_steps=500, obs_mode="structured",
                               max_steps_by_level=LONG_ROUTE_MAX_STEPS)
            self.assertEqual(e.scenario.max_steps, want, lv)
            self.assertEqual(e.max_steps, want, lv)

    def test_episode_runs_to_new_limit(self):
        """Agents standing still: the L2 episode must time out at step 1000, not 500."""
        e = make_couch_env(num_envs=2, n_agents=2, layout_level=2, seed=0, max_steps=500, obs_mode="structured",
                           max_steps_by_level=LONG_ROUTE_MAX_STEPS)
        obs = e.reset()
        first_done = None
        for t in range(1, 1001):
            obs, _, dones, _ = e.step(zero_act(obs, e))
            if bool(dones.any()) and first_done is None:
                first_done = t
        self.assertEqual(first_done, 1000)

    def test_run_episodes_uses_layout_limit(self):
        r = run_episodes(zero_act, level=5, n_agents=2, num_envs=2, max_steps=500,
                         env_extra={"max_steps_by_level": LONG_ROUTE_MAX_STEPS})
        self.assertEqual(r["max_steps"], 1000)
        r1 = run_episodes(zero_act, level=1, n_agents=2, num_envs=2, max_steps=500,
                          env_extra={"max_steps_by_level": LONG_ROUTE_MAX_STEPS})
        self.assertEqual(r1["max_steps"], 500)


if __name__ == "__main__":
    unittest.main()
