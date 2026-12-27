"""JobExecutor (the code inside SimulationActor), without Ray or a real Valkey: message order, the started event,
the result key stored before the result is published, replay files, and cancellation."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from service.dispatcher.executor import JobExecutor, read_replay  # noqa: E402
from service.replay_store import replay_name  # noqa: E402
from service.settings import (EVENTS_CHANNEL, cancel_key, channel, focus_key, progress_key, result_key,  # noqa: E402
                              start_key)
from service.simcore.config import DEFAULT_MODEL_PATH  # noqa: E402

HAVE_MODEL = DEFAULT_MODEL_PATH.exists()


class FakeValkey:
    """Records every write in order; enough of the Valkey API for JobExecutor."""

    def __init__(self):
        self.ops, self.kv = [], {}

    def set(self, key, value, ex=None):
        self.ops.append(("set", key, value))
        self.kv[key] = value

    def get(self, key):
        return self.kv.get(key)

    def exists(self, key):
        return int(key in self.kv)

    def publish(self, ch, data):
        self.ops.append(("publish", ch, data))

    def published(self, ch):
        return [json.loads(d) for op, c, d in self.ops if op == "publish" and c == ch]


def job(**kw):
    return {"id": "11111111-2222-3333-4444-555555555555", "layout": 1, "team_size": 2, "episodes": 2,
            "seed": 123, "attempt": 1, **kw}


@unittest.skipUnless(HAVE_MODEL, "serving model not found; run `python -m service.simcore.cli export`")
class TestJobExecutor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from service.simcore import load_serving_policy
        cls.policy = load_serving_policy()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.vk = FakeValkey()
        self.ex = JobExecutor(self.vk, self.policy, self.dir, key_ttl_s=60)

    def tearDown(self):
        self.tmp.cleanup()

    def test_messages_events_and_keys(self):
        j = job()
        out = self.ex.run(j)
        msgs = self.vk.published(channel(j["id"]))
        self.assertEqual(msgs[0]["type"], "start")
        self.assertEqual(msgs[-1]["type"], "result")
        self.assertTrue(all(m["type"] == "frame" for m in msgs[1:-1]))
        self.assertTrue(all(m["attempt"] == 1 for m in msgs))
        self.assertEqual(out["result"]["status"], "succeeded")
        self.assertEqual(out["policy"], self.policy.fingerprint)
        self.assertIsNotNone(out["time_to_first_frame_s"])

        events = self.vk.published(EVENTS_CHANNEL)
        self.assertEqual(events, [{"event": "started", "job_id": j["id"], "attempt": 1}])
        # the started event goes out after the start message, before any frame
        kinds = [(c, json.loads(d)["type"] if c != EVENTS_CHANNEL else "event")
                 for op, c, d in self.vk.ops if op == "publish"]
        self.assertEqual(kinds[:2], [(channel(j["id"]), "start"), (EVENTS_CHANNEL, "event")])

        self.assertEqual(json.loads(self.vk.kv[start_key(j["id"])])["type"], "start")
        self.assertEqual(json.loads(self.vk.kv[result_key(j["id"])]), msgs[-1])
        prog = json.loads(self.vk.kv[progress_key(j["id"])])
        self.assertEqual(prog["episodes_done"], 2)

    def test_result_key_is_stored_before_result_is_published(self):
        j = job()
        self.ex.run(j)
        set_at = next(i for i, (op, k, _) in enumerate(self.vk.ops) if op == "set" and k == result_key(j["id"]))
        pub_at = next(i for i, (op, c, d) in enumerate(self.vk.ops)
                      if op == "publish" and c == channel(j["id"]) and json.loads(d)["type"] == "result")
        self.assertLess(set_at, pub_at)

    def test_replay_written_and_readable(self):
        j = job()
        out = self.ex.run(j)
        self.assertEqual(out["replay"], str(self.dir / replay_name(j["id"])))
        msgs = read_replay(out["replay"])
        self.assertEqual(msgs, self.vk.published(channel(j["id"])))
        self.assertEqual(list(self.dir.glob("*.partial")), [])

    def test_replay_that_cannot_be_stored_does_not_fail_the_job(self):
        class NoStore:
            def save(self, partial, job_id):
                raise OSError("bucket not reachable")

        ex = JobExecutor(self.vk, self.policy, self.dir, store=NoStore())
        with self.assertLogs("service.dispatcher.executor", "ERROR"):
            out = ex.run(job())
        self.assertEqual(out["result"]["status"], "succeeded")
        self.assertIsNone(out["replay"])
        self.assertEqual(list(self.dir.iterdir()), [])      # the partial file is gone too

    def test_cancel_stops_and_leaves_no_replay(self):
        j = job(layout=5, episodes=2)
        self.vk.kv[cancel_key(j["id"])] = "1"
        out = self.ex.run(j)
        self.assertEqual(out["result"]["status"], "cancelled")
        self.assertIsNone(out["replay"])
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_focus_key_picks_the_episode(self):
        j = job(episodes=3)
        self.vk.kv[focus_key(j["id"])] = b"1"          # as the real client returns it
        self.ex.run(j)
        frames = [m for m in self.vk.published(channel(j["id"])) if m["type"] == "frame"]
        self.assertEqual(frames[0]["focus"], 1)

    def test_exception_removes_partial_replay(self):
        class Boom(FakeValkey):
            def publish(self, ch, data):
                if ch != EVENTS_CHANNEL and json.loads(data)["type"] == "frame":
                    raise RuntimeError("valkey down")
                super().publish(ch, data)

        ex = JobExecutor(Boom(), self.policy, self.dir)
        with self.assertRaises(RuntimeError):
            ex.run(job())
        self.assertEqual(list(self.dir.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
