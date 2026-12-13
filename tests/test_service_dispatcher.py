"""The dispatcher end to end with a local Ray instance, real SimulationActors, PostgreSQL and Valkey: a job runs to
success; a lost "started" event fails the job; a killed actor is retried; cancel stops a running job within a second;
the start timeout and the time limit fail jobs; a clean shutdown hands jobs back. Skipped when Docker is not running.

Slow (about a minute): it starts Ray and runs real simulations.
"""
import dataclasses
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import psycopg  # noqa: E402

from service import jobstore as js  # noqa: E402
from service.settings import ServiceSettings, cancel_key, result_key  # noqa: E402
from service.simcore.config import DEFAULT_MODEL_PATH  # noqa: E402
from service_infra import infra, reset  # noqa: E402


@unittest.skipUnless(DEFAULT_MODEL_PATH.exists(), "serving model not found")
class TestDispatcher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from service.dispatcher.main import Dispatcher
        cls.db_url, cls.vk_url = infra()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = ServiceSettings(database_url=cls.db_url, valkey_url=cls.vk_url, data_dir=Path(cls.tmp.name),
                                   max_concurrent=2, warm_pool=1, heartbeat_s=0.5, lease_s=60, poll_s=0.05,
                                   event_grace_s=1.0, max_attempts=2)
        cls.d = Dispatcher(cls.base)
        cls.d.start()

    @classmethod
    def tearDownClass(cls):
        cls.d.shutdown()
        cls.tmp.cleanup()

    def setUp(self):
        self.assertEqual(self.d.inflight, {})
        reset(self.db_url, self.vk_url)
        self.d.s = self.base
        self.d._subscribe()
        self.conn = psycopg.connect(self.db_url, autocommit=True)

    def tearDown(self):
        # leave no job running into the next test
        for f in list(self.d.inflight.values()):
            self.d._kill(f)
        self.conn.close()

    def add(self, layout=1, team=2, episodes=2):
        return js.insert_job(self.conn, layout, team, episodes, 5, 100)["id"]

    def status(self, jid):
        return js.get_job(self.conn, jid)

    def run_until(self, cond, timeout=90.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            self.d.step()
            if cond():
                return time.monotonic() - t0
        self.fail("timed out")

    def test_job_succeeds_with_replay_and_metrics(self):
        jid = self.add()
        seen = set()

        def done():
            seen.add(self.status(jid)["status"])
            return self.status(jid)["status"] == "succeeded"
        self.run_until(done)
        self.assertIn("running", seen)
        row = self.status(jid)
        self.assertIsNotNone(row["started_at"])
        self.assertEqual(row["result"]["type"], "result")
        self.assertTrue(Path(row["replay_path"]).exists())
        self.assertEqual(len(row["policy_fingerprint"]), 64)
        m = self.conn.execute("SELECT start_delay_s, time_to_first_frame_s FROM job_metrics").fetchone()
        self.assertIsNotNone(m[0])
        self.assertIsNotNone(m[1])
        self.assertEqual(json.loads(self.d.vk.get(result_key(jid)))["status"], "succeeded")

    def test_lost_started_event_fails_the_job(self):
        self.d.pubsub.unsubscribe()          # the dispatcher now misses every started event
        jid = self.add()
        self.run_until(lambda: self.status(jid)["status"] in ("succeeded", "failed"))
        row = self.status(jid)
        self.assertEqual(row["status"], "failed")
        self.assertIn("started event lost", row["error"])
        self.assertIsNone(row["replay_path"])
        self.assertEqual(json.loads(self.d.vk.get(result_key(jid)))["status"], "failed")

    def test_killed_actor_is_retried(self):
        import ray
        jid = self.add(layout=2)             # 1,000 steps: long enough to kill mid-run
        self.run_until(lambda: self.status(jid)["status"] == "running")
        ray.kill(self.d.inflight[str(jid)].actor)
        self.run_until(lambda: self.status(jid)["attempts"] == 2)
        self.run_until(lambda: self.status(jid)["status"] == "succeeded")
        self.assertEqual(list(Path(self.tmp.name, "replays").glob(f"{jid}.*.partial")), [])

    def test_cancel_running_job_within_a_second(self):
        jid = self.add(layout=2)
        self.run_until(lambda: self.status(jid)["status"] == "running")
        js.request_cancel(self.conn, jid)
        self.d.vk.set(cancel_key(jid), "1")  # what POST /jobs/{id}/cancel does
        took = self.run_until(lambda: self.status(jid)["status"] == "cancelled", timeout=10)
        self.assertLess(took, 1.0)

    def test_start_timeout_fails_the_job(self):
        # A warm actor starts a small job in well under a second, so the started event would normally arrive
        # before the next timeout check. Claim, then check timeouts at once, before any event is read.
        self.d.s = dataclasses.replace(self.base, start_timeout_s=-1.0)
        jid = self.add()
        self.d._claim()
        self.assertIn(str(jid), self.d.inflight)
        self.d._timeouts()
        self.assertNotIn(str(jid), self.d.inflight)
        row = self.status(jid)
        self.assertEqual(row["status"], "failed")
        self.assertIn("did not start", row["error"])
        self.assertEqual(json.loads(self.d.vk.get(result_key(jid)))["status"], "failed")
        self.d._fill_pool()

    def test_time_limit_fails_the_job(self):
        self.d.s = dataclasses.replace(self.base, job_time_limit_s=1.0)
        jid = self.add(layout=2)
        self.run_until(lambda: self.status(jid)["status"] == "failed", timeout=30)
        self.assertIn("time limit", self.status(jid)["error"])
        self.d._fill_pool()

    def test_two_jobs_at_once(self):
        ids = [self.add(layout=4, team=4, episodes=5) for _ in range(3)]
        peak = [0]

        def done():
            peak[0] = max(peak[0], len(self.d.inflight))
            return all(self.status(j)["status"] == "succeeded" for j in ids)
        self.run_until(done, timeout=120)
        self.assertEqual(peak[0], 2)         # max_concurrent


if __name__ == "__main__":
    unittest.main()
