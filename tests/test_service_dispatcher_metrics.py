"""Queue wait and time to first frame reach Prometheus: once per job, from submit, first attempts only.
PostgreSQL, Valkey and Ray are replaced by stand-ins, so this runs without Docker.
"""
import json
import sys
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from service.dispatcher import main as m  # noqa: E402
from service.settings import ServiceSettings  # noqa: E402


def read(hist):
    """(count, sum) of a histogram."""
    s = {x.name.rsplit("_", 1)[-1]: x.value for x in hist.collect()[0].samples if x.name.endswith(("_count", "_sum"))}
    return s["count"], s["sum"]


class TestDispatcherMetrics(unittest.TestCase):
    def setUp(self):
        self.d = m.Dispatcher(ServiceSettings())
        self.d._db = mock.Mock(closed=False, broken=False)
        self.d.vk, self.d.pubsub, self.d.max_concurrent = mock.Mock(), mock.Mock(), 1

    def run_job(self, attempts, since_submit="7.5", events=1):
        t0 = datetime(2026, 12, 20, tzinfo=timezone.utc)
        row = dict(id="job", layout=1, team_size=2, episodes=1, seed=1, attempts=attempts, created_at=t0,
                   claimed_at=t0 + timedelta(seconds=4))
        self.d.idle = [mock.Mock()]
        event = {"data": json.dumps({"event": "started", "job_id": "job", "attempt": attempts})}
        self.d.pubsub.get_message.side_effect = [event] * events + [None]
        marked = None if since_submit is None else {"id": "job", "since_submit_s": Decimal(since_submit)}
        before = read(m.QUEUE_WAIT), read(m.FIRST_FRAME)
        with mock.patch.object(m.js, "claim_next", return_value=row), \
                mock.patch.object(m.js, "mark_running", return_value=marked):
            self.d._claim()
            self.d._drain_events()
        after = read(m.QUEUE_WAIT), read(m.FIRST_FRAME)
        # Rounded: other tests in this process already added to the sums, so subtracting leaves a tiny float error.
        return [tuple(round(a - b, 6) for a, b in zip(x, y)) for x, y in zip(after, before)]

    def test_first_attempt_is_counted_once_from_submit(self):
        self.assertEqual(self.run_job(attempts=1, events=2), [(1, 4.0), (1, 7.5)])

    def test_retries_are_not_counted(self):
        self.assertEqual(self.run_job(attempts=2), [(0, 0), (0, 0)])

    def test_a_job_that_is_no_longer_ours_has_no_first_frame(self):
        self.assertEqual(self.run_job(attempts=1, since_submit=None), [(1, 4.0), (0, 0)])


if __name__ == "__main__":
    unittest.main()
