"""Simulation core for the simulation service (service/simcore): request limits, safe policy loading, message
order and shape, determinism, focus switching, cancellation and step limits."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from service.simcore import JobRequest, SimulationRunner, export_serving_checkpoint, load_serving_policy  # noqa: E402
from service.simcore.config import LIMITS, SOURCE_CHECKPOINT  # noqa: E402
from service.simcore.messages import wilson_ci  # noqa: E402

HAVE_CKPT = SOURCE_CHECKPOINT.exists()


def run_all(req, policy, **kw):
    return list(SimulationRunner(req, policy, **kw).run())


class TestJobRequest(unittest.TestCase):
    def test_valid(self):
        r = JobRequest(layout=4, team_size=8, episodes=LIMITS.max_episodes(8))
        self.assertIsNone(r.seed)

    def test_rejects_out_of_range(self):
        for bad in (dict(layout=0, team_size=2, episodes=1), dict(layout=6, team_size=2, episodes=1),
                    dict(layout=1, team_size=1, episodes=1), dict(layout=1, team_size=13, episodes=1),
                    dict(layout=1, team_size=2, episodes=0)):
            with self.assertRaises(ValidationError, msg=str(bad)):
                JobRequest(**bad)

    def test_episode_cap_by_team_size(self):
        for n in (2, 6, 7, 12):
            cap = LIMITS.max_episodes(n)
            JobRequest(layout=1, team_size=n, episodes=cap)
            with self.assertRaises(ValidationError):
                JobRequest(layout=1, team_size=n, episodes=cap + 1)

    def test_playback_delay(self):
        from service.simcore.config import expected_steps_per_s, playback_delay_s
        self.assertEqual(playback_delay_s(1, 2, 500), 2)             # far faster than real time: margin only
        self.assertGreater(playback_delay_s(5, 12, 1000), 5)          # slowest cell needs a real buffer
        self.assertGreater(playback_delay_s(5, 12, 1000), playback_delay_s(5, 8, 1000))
        a, b, c = (expected_steps_per_s(4, n) for n in (6, 7, 8))
        self.assertTrue(a > b > c)                                    # interpolated between measured sizes

    def test_wilson(self):
        lo, hi = wilson_ci(10, 10)
        self.assertEqual(hi, 1.0)
        self.assertTrue(0.6 < lo < 0.8)
        self.assertEqual(wilson_ci(0, 0), (0.0, 0.0))


@unittest.skipUnless(HAVE_CKPT, "v16 checkpoint not present")
class TestSimulationRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = export_serving_checkpoint(SOURCE_CHECKPOINT, Path(cls.tmp.name) / "v16.pt")
        cls.policy = load_serving_policy(cls.path)

    @classmethod
    def tearDownClass(cls):
        load_serving_policy.cache_clear()
        cls.tmp.cleanup()

    def test_serving_copy_is_weights_only_and_fingerprinted(self):
        data = torch.load(self.path, map_location="cpu", weights_only=True)  # must not need pickle
        self.assertEqual(self.policy.fingerprint, data["policy_sha256"])
        self.assertTrue(self.policy.fingerprint.startswith("c13448dc"))
        self.assertIs(load_serving_policy(self.path), self.policy)  # loaded once per process

    def test_altered_weights_rejected(self):
        data = torch.load(self.path, map_location="cpu", weights_only=True)
        k = next(k for k in data["model"] if k.startswith("actor"))
        data["model"][k] = data["model"][k] + 0.01
        bad = Path(self.tmp.name) / "bad.pt"
        torch.save(data, bad)
        with self.assertRaises(ValueError):
            load_serving_policy(bad)

    def test_message_order_and_shape(self):
        n, B = 3, 2
        msgs = run_all(JobRequest(layout=1, team_size=n, episodes=B, seed=11), self.policy)
        self.assertEqual(msgs[0]["type"], "start")
        self.assertEqual(msgs[-1]["type"], "result")
        frames = [m for m in msgs if m["type"] == "frame"]
        self.assertTrue(frames)
        self.assertTrue(all(len(m["frame"]) == 3 + 3 * n for m in [msgs[0]] + frames))
        self.assertEqual([m["seq"] for m in frames], list(range(1, len(frames) + 1)))
        self.assertEqual(len(msgs[0]["goals"]), B)
        self.assertIn("walls", msgs[0]["geometry"])
        self.assertGreaterEqual(msgs[0]["playback_delay_s"], 2)
        self.assertIn("status", frames[-1])
        self.assertEqual(len(frames[-1]["status"]), B)
        res = msgs[-1]
        self.assertEqual(res["successes"] + res["failures"] + res["unfinished"], B)
        self.assertEqual(res["policy"], self.policy.fingerprint)

    def test_deterministic_for_a_seed(self):
        req = JobRequest(layout=4, team_size=4, episodes=2, seed=5)
        a = run_all(req, self.policy)
        b = run_all(req, self.policy)
        strip = lambda ms: [{k: v for k, v in m.items() if k not in ("wall_time_s", "batch_steps_per_s")} for m in ms]
        self.assertEqual(strip(a), strip(b))

    def test_server_picks_seed_when_missing(self):
        r = SimulationRunner(JobRequest(layout=1, team_size=2, episodes=1), self.policy)
        self.assertIsInstance(r.seed, int)

    def test_focus_moves_to_running_episode(self):
        msgs = run_all(JobRequest(layout=1, team_size=2, episodes=4, seed=3), self.policy)
        frames = [m for m in msgs if m["type"] == "frame"]
        focuses = [m["focus"] for m in frames]
        self.assertEqual(focuses[0], 0)
        self.assertEqual(focuses, sorted(focuses))  # focus only moves forward, to the lowest running episode

    def test_viewer_picks_the_focus(self):
        req = JobRequest(layout=1, team_size=2, episodes=4, seed=3)
        auto = run_all(req, self.policy)
        # Ask for episode 2 all the time: it is shown until it ends, then the lowest running episode is.
        picked = run_all(req, self.policy, pick_focus=lambda: 2)
        frames = [m for m in picked if m["type"] == "frame"]
        self.assertEqual(frames[0]["focus"], 2)
        ended = next((i for i, m in enumerate(frames) if m["focus"] != 2), len(frames))
        for m in frames[ended:]:                      # an ended episode is not shown again
            self.assertNotEqual(m["focus"], 2)
        self.assertEqual(picked[-1]["successes"], auto[-1]["successes"])   # watching changes nothing
        self.assertEqual(picked[-1]["steps"], auto[-1]["steps"])

    def test_focus_outside_the_job_is_ignored(self):
        req = JobRequest(layout=1, team_size=2, episodes=2, seed=3)
        for k in (2, -1):
            msgs = run_all(req, self.policy, pick_focus=lambda k=k: k)
            self.assertEqual(msgs[1]["focus"], 0)

    def test_cancel_stops_job(self):
        calls = {"n": 0}

        def stop():
            calls["n"] += 1
            return calls["n"] > 5

        msgs = run_all(JobRequest(layout=2, team_size=2, episodes=2, seed=1), self.policy, should_stop=stop)
        self.assertEqual(msgs[-1]["status"], "cancelled")
        self.assertEqual(msgs[-1]["steps"], 5)

    def test_long_route_step_limit(self):
        r = SimulationRunner(JobRequest(layout=2, team_size=2, episodes=1, seed=0), self.policy)
        start = next(iter(r.run()))
        self.assertEqual(start["max_steps"], 1000)
        r = SimulationRunner(JobRequest(layout=4, team_size=2, episodes=1, seed=0), self.policy)
        self.assertEqual(next(iter(r.run()))["max_steps"], 500)


if __name__ == "__main__":
    unittest.main()
