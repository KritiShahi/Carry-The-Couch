"""Milestone 2 verification suite: shared policy, buffer/GAE, MAPPO update, checkpoints, identity."""
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.env.wrappers import make_couch_env  # noqa: E402
from src.models.shared_policy import SharedActorCritic  # noqa: E402
from src.training.buffer import compute_gae  # noqa: E402
from src.training.collector import EnvGroup, RewardScaler  # noqa: E402
from src.training.mappo import MAPPO, PPOConfig  # noqa: E402
from src.training.state import AGENT_STATE_DIM, GLOBAL_DIM, build_step_batch, flatten_agents  # noqa: E402
from src.training.train import build_policy, load_config, load_policy, save_checkpoint, train  # noqa: E402


def make_policy(critic="mappo"):
    torch.manual_seed(0)
    return SharedActorCritic(
        critic_type=critic,
        global_dim=GLOBAL_DIM if critic == "mappo" else 0,
        agent_state_dim=AGENT_STATE_DIM if critic == "mappo" else 0,
    )


def env_batch(n_agents=3, num_envs=6, level=1, seed=0):
    env = make_couch_env(num_envs=num_envs, n_agents=n_agents, layout_level=level, seed=seed, obs_mode="structured")
    obs = env.reset()
    return env, build_step_batch(obs, env.scenario, with_global=True)


class TestMAPPO(unittest.TestCase):
    def test_01_forward_shapes_and_bounds(self):
        """Actor/critic shapes for N in {2,3,4,8}; env actions in [-1,1]; finite log-probs."""
        policy = make_policy()
        for n in (2, 3, 4, 8):
            _, batch = env_batch(n_agents=n, num_envs=5)
            flat = flatten_agents(batch)
            action, logp, value = policy.act(flat)
            self.assertEqual(tuple(action.shape), (5 * n, 2))
            self.assertEqual(tuple(logp.shape), (5 * n,))
            self.assertEqual(tuple(value.shape), (5 * n,))
            self.assertTrue(torch.isfinite(logp).all() and torch.isfinite(value).all())
            env_act = action.clamp(-1, 1)
            self.assertTrue(((env_act >= -1) & (env_act <= 1)).all())
            # actions reshape back to (B, N, 2)
            self.assertEqual(tuple(env_act.view(5, n, 2).shape), (5, n, 2))

    def test_02_permutation_invariance(self):
        """Shuffling teammate order (and padding) leaves actor and critic outputs unchanged."""
        policy = make_policy()
        _, batch = env_batch(n_agents=4, num_envs=6)
        flat = flatten_agents(batch)
        with torch.no_grad():
            d0 = policy.distribution(flat).mean
            v0 = policy.value(flat)
            perm = torch.randperm(flat["peer_feats"].shape[1])
            shuffled = dict(flat)
            shuffled["peer_feats"] = flat["peer_feats"][:, perm]
            shuffled["peer_mask"] = flat["peer_mask"][:, perm]
            aperm = torch.randperm(flat["agent_set"].shape[1])
            shuffled["agent_set"] = flat["agent_set"][:, aperm]
            shuffled["agent_mask"] = flat["agent_mask"][:, aperm]
            # add a padded (masked-out) garbage slot: must not change anything
            shuffled["peer_feats"] = torch.cat([shuffled["peer_feats"], 99 * torch.ones_like(shuffled["peer_feats"][:, :1])], 1)
            shuffled["peer_mask"] = torch.cat([shuffled["peer_mask"], torch.zeros_like(shuffled["peer_mask"][:, :1])], 1)
            d1 = policy.distribution(shuffled).mean
            v1 = policy.value(shuffled)
        self.assertTrue(torch.allclose(d0, d1, atol=1e-5))
        self.assertTrue(torch.allclose(v0, v1, atol=1e-5))

    def test_03_permutation_equivariance_team(self):
        """Permuting the agents permutes the team's actions identically (shared weights, no IDs)."""
        policy = make_policy()
        _, batch = env_batch(n_agents=3, num_envs=4)
        with torch.no_grad():
            a = policy.distribution(flatten_agents(batch)).mean.view(4, 3, 2)
            perm = torch.tensor([2, 0, 1])
            pb = {k: v[:, perm] for k, v in batch.items()}
            ap = policy.distribution(flatten_agents(pb)).mean.view(4, 3, 2)
        self.assertTrue(torch.allclose(a[:, perm], ap, atol=1e-6))

    def test_04_gae_against_reference(self):
        """GAE matches a hand computation incl. a terminated and a truncated (bootstrapped) step."""
        g, lam = 0.9, 0.8
        r = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]).view(5, 1, 1)
        v = torch.tensor([0.5, 0.4, 0.3, 0.2, 0.1]).view(5, 1, 1)
        term = torch.tensor([False, True, False, False, False]).view(5, 1)
        trunc = torch.tensor([False, False, False, True, False]).view(5, 1)
        boot = torch.zeros(5, 1, 1)
        boot[3] = 7.0                       # V(s_final) at the truncation
        last_v = torch.tensor([[0.6]])
        adv, ret = compute_gae(r, v, term, trunc, boot, last_v, g, lam)
        # manual reference
        d4 = 5.0 + g * 0.6 - 0.1
        a4 = d4
        d3 = 4.0 + g * 7.0 - 0.2           # truncated: bootstrap from stored final value
        a3 = d3                              # episode boundary: no carry from t=4
        d2 = 3.0 + g * 0.2 - 0.3
        a2 = d2 + g * lam * a3
        d1 = 2.0 + 0.0 - 0.4                 # terminated: no bootstrap
        a1 = d1
        d0 = 1.0 + g * 0.4 - 0.5
        a0 = d0 + g * lam * a1
        expected = torch.tensor([a0, a1, a2, a3, a4]).view(5, 1, 1)
        self.assertTrue(torch.allclose(adv, expected, atol=1e-6), f"{adv.flatten()} vs {expected.flatten()}")
        self.assertTrue(torch.allclose(ret, expected + v, atol=1e-6))

    def test_05_logprob_consistency(self):
        """Stored log-prob of the UNclipped action equals a fresh recompute."""
        policy = make_policy()
        _, batch = env_batch(n_agents=2, num_envs=8)
        flat = flatten_agents(batch)
        action, logp, _ = policy.act(flat)
        new_logp, ent, _ = policy.evaluate_actions(flat, action)
        self.assertTrue(torch.allclose(logp, new_logp, atol=1e-5))
        expected_ent = (0.5 + 0.5 * math.log(2 * math.pi) + policy.actor_log_std).sum()
        self.assertTrue(torch.allclose(ent, expected_ent.expand_as(ent), atol=1e-5))

    def test_06_gradient_step(self):
        """One MAPPO update gives finite, non-zero grads in phi, rho, trunk, actor and critic."""
        policy = make_policy()
        group = EnvGroup(level=1, n_agents=3, num_envs=4, seed=1, noise_sigma=0.05, max_steps=10,
                         pos_tol=0.2, rot_tol=0.15, with_global=True)
        buf, last_v, eps = group.collect(policy, 16, RewardScaler(0.99))
        buf.compute_returns(last_v, 0.99, 0.95)
        data = buf.flatten(2, 3)
        algo = MAPPO(policy, PPOConfig(epochs=1, num_minibatches=1, target_kl=0))
        before = {k: v.clone() for k, v in policy.state_dict().items()}
        # inspect grads of one full-batch loss
        new_logp, ent, v = policy.evaluate_actions({k: data[k] for k in data if k not in
                                                    ("actions", "logp", "values", "advantages", "returns")}, data["actions"])
        loss = -(new_logp * data["advantages"]).mean() + ((v - data["returns"]) ** 2).mean() - 0.01 * ent.mean()
        loss.backward()
        for prefix in ("actor_peers.phi", "actor_peers.rho", "actor_trunk", "actor_mean", "actor_log_std",
                       "critic_peers", "critic_team", "critic_trunk", "critic_head"):
            grads = [p.grad for n, p in policy.named_parameters() if n.startswith(prefix)]
            self.assertTrue(grads and all(gr is not None and torch.isfinite(gr).all() for gr in grads), prefix)
            self.assertTrue(any(gr.abs().sum() > 0 for gr in grads), f"zero grad in {prefix}")
        policy.zero_grad()
        stats = algo.update(data, ent_coef=0.01)
        self.assertTrue(all(math.isfinite(stats[k]) for k in ("policy_loss", "value_loss", "entropy")))
        changed = any(not torch.equal(before[k], v) for k, v in policy.state_dict().items() if k.startswith("actor"))
        self.assertTrue(changed)
        # max_steps=10 < 16 rollout steps: every env must have finished and been reset once
        self.assertEqual(len(eps), 4)
        self.assertTrue(buf.data["truncated"].any())
        self.assertTrue((buf.data["bootstrap_values"][buf.data["truncated"]] != 0).any())

    def test_07_checkpoint_roundtrip(self):
        """Save/load keeps the policy hash, normalizer stats and deterministic actions identical."""
        tmp = Path(tempfile.mkdtemp())
        try:
            cfg = load_config(None)
            policy = build_policy(cfg)
            _, batch = env_batch(n_agents=3, num_envs=4)
            flat = flatten_agents(batch)
            policy.update_normalizers(flat)
            algo = MAPPO(policy, PPOConfig())
            save_checkpoint(tmp / "c.pt", policy, algo, RewardScaler(0.99), cfg, {"global_iter": 0})
            loaded = load_policy(str(tmp / "c.pt"))
            self.assertEqual(policy.actor_parameters_sha256(), loaded.actor_parameters_sha256())
            self.assertTrue(torch.equal(policy.obs_rms.mean, loaded.obs_rms.mean))
            with torch.no_grad():
                self.assertTrue(torch.equal(policy.distribution(flat).mean, loaded.distribution(flat).mean))
            # tampering is detected
            ck = torch.load(tmp / "c.pt", weights_only=False)
            ck["model"]["actor_mean.bias"] += 1.0
            torch.save(ck, tmp / "bad.pt")
            with self.assertRaises(ValueError):
                load_policy(str(tmp / "bad.pt"))
        finally:
            shutil.rmtree(tmp)

    def test_08_no_identity_inputs(self):
        """Swapping two agents' physical states swaps their observations exactly (obs carry no ID)."""
        env = make_couch_env(num_envs=3, n_agents=3, layout_level=1, seed=3, obs_mode="structured", noise_sigma=0.0)
        env.reset()
        sc = env.scenario
        a0, a1 = sc.world.agents[0], sc.world.agents[1]
        obs = [sc.observation(a) for a in sc.world.agents]
        p0, r0, p1, r1 = a0.state.pos.clone(), a0.state.rot.clone(), a1.state.pos.clone(), a1.state.rot.clone()
        a0.set_pos(p1, batch_index=None); a0.set_rot(r1, batch_index=None)
        a1.set_pos(p0, batch_index=None); a1.set_rot(r0, batch_index=None)
        swapped = [sc.observation(a) for a in sc.world.agents]
        for key in ("obs_flat", "peer_feats", "peer_mask"):
            self.assertTrue(torch.allclose(obs[0][key].float(), swapped[1][key].float(), atol=1e-5), key)
            self.assertTrue(torch.allclose(obs[1][key].float(), swapped[0][key].float(), atol=1e-5), key)
        # observation dims are fixed and contain no index-like features
        self.assertEqual(obs[0]["obs_flat"].shape[-1], 20)

    def test_09_training_smoke(self):
        """End-to-end pipeline: 2 tiny phases, eval, checkpoints and logs written, metrics finite."""
        tmp = Path(tempfile.mkdtemp())
        try:
            cfg = load_config(str(PROJECT_ROOT / "configs" / "mappo_smoke.json"))
            cfg["phases"][0]["max_steps"] = 20      # force episode ends + resets inside the rollout
            summary = train(cfg, "test_smoke", out_root=tmp, verbose=False)
            run = tmp / "runs" / "test_smoke"
            for f in ("config.json", "metrics.csv", "eval.csv", "final_eval.json"):
                self.assertTrue((run / f).exists(), f)
            self.assertTrue((tmp / "checkpoints" / "test_smoke" / "latest.pt").exists())
            self.assertEqual(summary["iterations"], 4)
            rows = (run / "metrics.csv").read_text().splitlines()
            self.assertEqual(len(rows), 5)
            saved = json.loads((run / "config.json").read_text())
            self.assertIn("versions", saved)
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
