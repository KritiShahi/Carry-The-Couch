"""v13 additions: hold requirement, precision potential, settling penalty, value normalization."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.env.wrappers import make_couch_env  # noqa: E402
from src.training.mappo import MAPPO, PPOConfig  # noqa: E402
from src.training.train import build_policy, load_config, load_policy, save_checkpoint, train  # noqa: E402


def zero_actions(env):
    return [torch.zeros(env.num_envs, 2) for _ in env.agents]


def put_couch_on_goal(env):
    sc = env.scenario
    sc.couch.set_pos(sc.goal.state.pos.clone(), batch_index=None)
    sc.couch.set_rot(sc.target_rot.clone(), batch_index=None)
    sc.couch.state.vel.zero_()
    sc.couch.state.ang_vel.zero_()


class TestV13Env(unittest.TestCase):
    def test_hold_delays_success(self):
        """With hold_steps=5 the couch must sit inside the tolerances for 5 steps before success/done."""
        env = make_couch_env(num_envs=4, n_agents=2, layout_level=1, seed=1, obs_mode="structured",
                             success_pos_tol=0.3, success_rot_tol=0.3, hold_steps=5, max_steps=100)
        env.reset()
        put_couch_on_goal(env)
        for t in range(1, 6):
            _, _, dones, infos = env.step(zero_actions(env))
            if t < 5:
                self.assertFalse(infos[0]["success"].any(), f"success too early at step {t}")
                self.assertFalse(dones.any())
            else:
                self.assertTrue(infos[0]["success"].all())
                self.assertTrue(dones.all())

    def test_no_hold_is_immediate(self):
        env = make_couch_env(num_envs=4, n_agents=2, layout_level=1, seed=1, obs_mode="structured",
                             success_pos_tol=0.3, success_rot_tol=0.3, max_steps=100)
        env.reset()
        put_couch_on_goal(env)
        _, _, dones, infos = env.step(zero_actions(env))
        self.assertTrue(infos[0]["success"].all() and dones.all())

    def test_precision_potential_shape(self):
        env = make_couch_env(num_envs=2, n_agents=2, layout_level=1, seed=1, obs_mode="structured",
                             precision_weight=10.0)
        sc = env.scenario
        rot = torch.tensor([0.3, 0.087])
        p = sc._precision_potential(rot, torch.tensor([0.05, 0.05]))
        self.assertGreater(p[1].item(), p[0].item())   # 5 deg pays more than 17 deg
        self.assertLessEqual(p.max().item(), 10.0)
        far = sc._precision_potential(torch.tensor([0.0]), torch.tensor([2.0]))
        self.assertLess(far.item(), 1e-6)               # no effect far from the goal

    def test_new_terms_off_by_default(self):
        """Defaults leave the reward unchanged (same seed, same actions -> same rewards)."""
        g = torch.Generator().manual_seed(0)
        acts = [[torch.rand(4, 2, generator=g) * 2 - 1 for _ in range(2)] for _ in range(20)]

        def rollout(**kw):
            env = make_couch_env(num_envs=4, n_agents=2, layout_level=1, seed=5, obs_mode="structured",
                                 noise_sigma=0.0, **kw)
            env.reset()
            return [torch.stack(env.step([x.clone() for x in a])[1]) for a in acts]

        for x, y in zip(rollout(), rollout(precision_weight=0.0, hold_steps=0, settle_penalty=0.0)):
            self.assertTrue(torch.allclose(x, y))


class TestValueNorm(unittest.TestCase):
    def test_value_norm_roundtrip_and_update(self):
        cfg = load_config(str(PROJECT_ROOT / "configs" / "mappo_smoke.json"))
        cfg["model"]["value_norm"] = True
        policy = build_policy(cfg)
        self.assertTrue(policy.value_norm and policy.config.get("value_norm"))
        x = torch.randn(100) * 30 + 7
        policy.ret_rms.update(x.unsqueeze(-1))
        self.assertTrue(torch.allclose(policy.denormalize_value(policy.normalize_value(x)), x, atol=1e-4))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.pt"
            save_checkpoint(path, policy, MAPPO(policy, PPOConfig()), None, cfg, {})
            loaded = load_policy(str(path))
            self.assertTrue(torch.allclose(loaded.ret_rms.mean, policy.ret_rms.mean))

    def test_old_config_has_no_value_norm_key(self):
        cfg = load_config(str(PROJECT_ROOT / "configs" / "mappo_smoke.json"))
        self.assertNotIn("value_norm", build_policy(cfg).config)   # old checkpoints keep loading/warm-starting

    def test_training_smoke_with_v13_features(self):
        cfg = load_config(str(PROJECT_ROOT / "configs" / "mappo_smoke.json"))
        cfg["model"]["value_norm"] = True
        cfg["track_best_official"] = True
        cfg["env_kwargs"] = {**cfg.get("env_kwargs", {}), "precision_weight": 10.0}
        for p in cfg["phases"]:
            p["env_kwargs"] = {**p.get("env_kwargs", {}), "hold_steps": 3, "settle_penalty": 0.5}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            train(cfg, "test_v13", out_root=tmp, verbose=False)
            self.assertTrue((tmp / "checkpoints" / "test_v13" / "best_official_L1.pt").exists())


if __name__ == "__main__":
    unittest.main()
