"""v16: warm start from a no-lidar policy expanded with zero-weight lidar inputs, per-subset phase tags, and the v16
config (solid walls, long routes on L2/L5, staged layouts)."""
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
from src.training.state import build_step_batch, flatten_agents  # noqa: E402
from src.training.train import (build_policy, expand_for_sensing, load_config, phase_tag,  # noqa: E402
                                save_checkpoint, sensing_stats, train)
from src.training.mappo import MAPPO, PPOConfig  # noqa: E402

V16 = PROJECT_ROOT / "configs" / "mappo_mix_v16.json"


def no_lidar(cfg):
    c = copy.deepcopy(cfg)
    for k in ("lidar_rays", "lidar_range", "couch_lidar_rays", "couch_lidar_range"):
        c["env_kwargs"].pop(k, None)
    return c


def batch_for(cfg, level, envs=16):
    env = make_couch_env(num_envs=envs, n_agents=2, layout_level=level, seed=11, max_steps=50, obs_mode="structured",
                         **cfg["env_kwargs"])
    return env, flatten_agents(build_step_batch(env.reset(), env.scenario))


class TestExpandForSensing(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = load_config(str(V16))
        self.old = build_policy(no_lidar(self.cfg))
        # make the old policy non-trivial: random weights everywhere and fitted normalisers
        with torch.no_grad():
            for p in self.old.parameters():
                p.add_(0.1 * torch.randn_like(p))
        _, b = batch_for(no_lidar(self.cfg), 2)
        self.old.update_normalizers(b)
        self.old.eval()

    def test_identical_outputs(self):
        new = build_policy(self.cfg)
        expand_for_sensing(self.old.state_dict(), self.old.config, new, sensing_stats(self.cfg, envs_per_level=8))
        new.eval()
        for lv in (1, 2, 3, 4, 5):
            _, b = batch_for(self.cfg, lv)
            self.assertEqual(b["obs_flat"].shape[-1], 36)
            bo = {**b, "obs_flat": b["obs_flat"][..., :20], "global_flat": b["global_flat"][..., :21]}
            self.assertTrue(torch.equal(new.distribution(b).mean, self.old.distribution(bo).mean), lv)
            self.assertTrue(torch.equal(new.value(b), self.old.value(bo)), lv)

    def test_lidar_weights_zero_and_stats_set(self):
        new = build_policy(self.cfg)
        st = sensing_stats(self.cfg, envs_per_level=8)
        expand_for_sensing(self.old.state_dict(), self.old.config, new, st)
        self.assertTrue(bool((new.actor_trunk[0].weight[:, 20:36] == 0).all()))
        self.assertTrue(torch.allclose(new.obs_rms.mean[20:], st["obs_mean"]))
        self.assertTrue(torch.equal(new.obs_rms.mean[:20], self.old.obs_rms.mean))

    def test_rejects_other_model_changes(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["model"]["hidden"] = 64
        with self.assertRaises(ValueError):
            expand_for_sensing(self.old.state_dict(), self.old.config, build_policy(cfg))


class TestPhaseTag(unittest.TestCase):
    def test_tags(self):
        self.assertEqual(phase_tag({"level": 1}), "1")
        self.assertEqual(phase_tag({"level_mix": {"1": .2, "2": .2, "3": .2, "4": .2, "5": .2}}), "mix")   # v15 name
        self.assertEqual(phase_tag({"level_mix": {"3": .4, "1": .6}}), "mix13")


class TestV16Config(unittest.TestCase):
    def test_config(self):
        cfg = load_config(str(V16))
        self.assertTrue(cfg["env_kwargs"]["solid_walls"])
        self.assertTrue(cfg["env_kwargs"]["route_progress"])
        self.assertEqual(cfg["env_kwargs"]["max_steps_by_level"], {"2": 1000, "5": 1000})
        self.assertTrue(cfg["init_expand_sensing"])
        for ph in cfg["phases"]:
            self.assertAlmostEqual(sum(ph["level_mix"].values()), 1.0, places=6)
            self.assertGreaterEqual(ph["level_mix"]["1"], 0.3)        # L1 share never below 30%
        self.assertEqual(sorted(int(k) for k in cfg["phases"][-1]["level_mix"]), [1, 2, 3, 4, 5])

    def test_warm_start_smoke(self):
        """One iteration of a tiny v16-style run warm-started from a no-lidar checkpoint."""
        cfg = load_config(str(V16))
        with tempfile.TemporaryDirectory() as d:
            old_cfg = no_lidar(cfg)
            old = build_policy(old_cfg)
            ck = Path(d) / "old.pt"
            save_checkpoint(ck, old, MAPPO(old, PPOConfig(**cfg["ppo"])), None, old_cfg, {})
            cfg["init_checkpoint"] = str(ck)
            cfg["envs_total"], cfg["rollout_steps"], cfg["eval"] = 40, 8, {"every": 1, "num_envs": 4}
            cfg["track_best_official"] = False
            cfg["phases"] = [dict(cfg["phases"][3], max_iterations=1)]
            cfg["final_eval"] = dict(cfg["final_eval"], team_sizes=[2])
            out = train(cfg, "v16_smoke", out_root=Path(d), verbose=False)
            self.assertEqual(out["iterations"], 1)
            limits = {r["level"]: r["max_steps"] for r in out["final_eval_official_tolerances"]}
            self.assertEqual(limits, {1: 500, 2: 1000, 3: 500, 4: 500, 5: 1000})


if __name__ == "__main__":
    unittest.main()
