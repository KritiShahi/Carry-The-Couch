"""v15 features: lidar readings, L3 corridor inset, mixed-layout training, and backward compatibility (all off by
default, so v1-v14 behave exactly as before)."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.env.wrappers import make_couch_env  # noqa: E402
from src.training.state import GLOBAL_DIM, build_step_batch  # noqa: E402


def env(level, n=2, envs=8, **kw):
    e = make_couch_env(num_envs=envs, n_agents=n, layout_level=level, seed=5, max_steps=50, obs_mode="structured",
                       couch_mass=20.0, shape_aware_spawn=True, safe_spawn=True, **kw)
    return e, e.reset()


class TestLidar(unittest.TestCase):
    def test_off_by_default(self):
        e, obs = env(2)
        self.assertEqual(obs[0]["obs_flat"].shape[-1], 20)
        self.assertEqual(build_step_batch(obs, e.scenario)["global_flat"].shape[-1], GLOBAL_DIM)

    def test_widths(self):
        e, obs = env(2, lidar_rays=16, couch_lidar_rays=12)
        self.assertEqual(obs[0]["obs_flat"].shape[-1], 36)
        self.assertEqual(build_step_batch(obs, e.scenario)["global_flat"].shape[-1], GLOBAL_DIM + 12)
        lid = obs[0]["obs_flat"][:, 20:]
        self.assertTrue(bool(((lid >= 0) & (lid <= 1)).all()))

    def test_open_floor_edge_distance(self):
        """L1 has no walls: from (1, 0.5) the edges (+-3) are 2 m (+x), 2.5 m (+y), 4 m (-x), 3.5 m (-y) away."""
        e, _ = env(1)
        sc = e.scenario
        d = sc.lidar(torch.tensor([[1.0, 0.5]]), torch.tensor([0.0]), 4, 3.0)[0]
        self.assertAlmostEqual(d[0].item(), 2.0 / 3.0, places=4)   # +x
        self.assertAlmostEqual(d[1].item(), 2.5 / 3.0, places=4)   # +y
        self.assertAlmostEqual(d[2].item(), 1.0, places=4)         # -x: beyond range
        self.assertAlmostEqual(d[3].item(), 1.0, places=4)         # -y: beyond range
        # rays turn with the heading: facing +y, ray 0 now reads the +y edge
        d90 = sc.lidar(torch.tensor([[1.0, 0.5]]), torch.tensor([1.5707963]), 4, 3.0)[0]
        self.assertAlmostEqual(d90[0].item(), 2.5 / 3.0, places=4)

    def test_wall_hit(self):
        """L2 dividing wall: a ray toward the wall reads less than the same ray with the wall ignored."""
        e, _ = env(2)
        sc = e.scenario
        o = sc.layout.get_obstacles()[0]
        origin = torch.tensor([[o["x"] - 1.0, o["y"]]])
        d = sc.lidar(origin, torch.tensor([0.0]), 1, 5.0)[0, 0].item() * 5.0
        self.assertAlmostEqual(d, 1.0 - o["length"] / 2.0, places=3)


class TestCorridorInset(unittest.TestCase):
    def test_agents_can_get_behind(self):
        _, _ = env(3)
        e, _ = env(3, envs=200, corridor_inset=True)
        sc = e.scenario
        back = sc.couch.state.pos[:, 0] - sc.layout.config.couch_length / 2.0
        self.assertTrue(bool((back > -3.0 + 0.45).all()))                 # room for an agent (0.4 m) behind
        self.assertTrue(bool((sc.goal.state.pos[:, 0] + 0.6 < 3.0).all()))  # parked couch stays inside the arena

    def test_off_by_default_unchanged(self):
        e, _ = env(3, envs=50)
        self.assertTrue(bool((e.scenario.couch.state.pos[:, 0] < -2.6).all()))


class TestSpawnBehindSafe(unittest.TestCase):
    def test_no_invalid_behind_starts(self):
        for level in range(2, 6):
            e, _ = env(level, envs=64, spawn_behind_prob=1.0, corridor_inset=True)
            sc = e.scenario
            pos = torch.stack([a.state.pos for a in sc.world.agents], 1)
            ok = sc.layout.spawn_point_ok(pos, sc.couch.state.pos, sc.couch.state.rot)
            self.assertTrue(bool(ok.all()), f"invalid behind-start on L{level}")


class TestMixedTrainingSmoke(unittest.TestCase):
    def test_mixed_lidar_run_and_eval(self):
        from src.training.evaluate import policy_act_fn
        from src.training.train import load_policy, train
        cfg = json.loads((PROJECT_ROOT / "configs" / "mappo_mix_v15.json").read_text())
        cfg = copy.deepcopy(cfg)
        cfg["envs_total"] = 40
        cfg["eval"]["num_envs"] = 4
        cfg["checkpoint_every"] = 1
        cfg["rollout_steps"] = 16
        cfg["phases"] = cfg["phases"][:1]
        cfg["phases"][0]["max_iterations"] = 1
        cfg["final_eval"]["max_steps"] = 20
        with tempfile.TemporaryDirectory() as d:
            s = train(cfg, "v15_smoke", out_root=Path(d), verbose=False)
            self.assertEqual(sorted({r["level"] for r in s["final_eval_official_tolerances"]}), [1, 2, 3, 4, 5])
            pol = load_policy(str(Path(d) / "checkpoints" / "v15_smoke" / "latest.pt"))
            self.assertEqual(pol.config["obs_dim"], 20 + cfg["env_kwargs"]["lidar_rays"])
            self.assertEqual(policy_act_fn(pol).env_kwargs["lidar_rays"], cfg["env_kwargs"]["lidar_rays"])

    def test_v13_checkpoint_still_loads(self):
        from src.training.train import load_policy
        p = PROJECT_ROOT / "checkpoints" / "mappo_l1_v13_s0" / "latest.pt"
        if not p.exists():
            self.skipTest("v13 checkpoint not present")
        pol = load_policy(str(p))
        self.assertNotIn("obs_dim", pol.config)
        self.assertNotIn("sensing", pol.config)


if __name__ == "__main__":
    unittest.main()
