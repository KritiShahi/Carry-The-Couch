"""The PostgreSQL job store and queue (service/jobstore.py) against a real PostgreSQL: migrations, the queue limit,
claims racing, leases, retries, expiry, cancellation and the attempt guard. Skipped when Docker is not running."""
import sys
import threading
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import psycopg  # noqa: E402

from service import jobstore as js  # noqa: E402
from service_infra import infra, reset  # noqa: E402


class TestJobStore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db_url, cls.vk_url = infra()

    def setUp(self):
        reset(self.db_url, self.vk_url)
        self.conn = psycopg.connect(self.db_url, autocommit=True)

    def tearDown(self):
        self.conn.close()

    def add(self, n=1, max_queue=100):
        return [js.insert_job(self.conn, 1, 2, 2, 7, max_queue) for _ in range(n)]

    def age(self, job_id, column, seconds):
        self.conn.execute(f"UPDATE jobs SET {column} = now() - make_interval(secs => %s) WHERE id = %s",
                          (seconds, job_id))

    def test_migrations_are_idempotent(self):
        from service.migrate import upgrade
        upgrade(self.db_url)
        upgrade(self.db_url)
        rev = self.conn.execute("SELECT version_num FROM alembic_version").fetchone()[0]
        self.assertEqual(rev, "0002")

    def test_insert_and_queue_limit(self):
        rows = self.add(3, max_queue=2)
        self.assertIsNotNone(rows[0])
        self.assertIsNotNone(rows[1])
        self.assertIsNone(rows[2])            # queue full
        self.assertEqual(rows[0]["status"], "queued")
        self.assertEqual(rows[0]["attempts"], 0)

    def test_claim_in_order_and_once(self):
        a, b = self.add(2)
        c1 = js.claim_next(self.conn, "w1")
        c2 = js.claim_next(self.conn, "w1")
        self.assertEqual((c1["id"], c2["id"]), (a["id"], b["id"]))
        self.assertEqual(c1["status"], "starting")
        self.assertEqual(c1["attempts"], 1)
        self.assertIsNone(js.claim_next(self.conn, "w1"))

    def test_two_claimers_race_for_one_job(self):
        for _ in range(20):
            reset(self.db_url, self.vk_url)
            self.add(1)
            got, barrier = [], threading.Barrier(2)

            def claim(worker):
                with psycopg.connect(self.db_url, autocommit=True) as c:
                    barrier.wait()
                    got.append(js.claim_next(c, worker))

            ts = [threading.Thread(target=claim, args=(w,)) for w in ("w1", "w2")]
            [t.start() for t in ts]
            [t.join() for t in ts]
            self.assertEqual(sum(r is not None for r in got), 1)

    def test_running_and_finish_guarded_by_owner_and_attempt(self):
        (j,) = self.add(1)
        c = js.claim_next(self.conn, "w1")
        self.assertFalse(js.mark_running(self.conn, j["id"], "w2", 1))      # not the owner
        self.assertFalse(js.mark_running(self.conn, j["id"], "w1", 2))      # wrong attempt
        row = js.mark_running(self.conn, j["id"], "w1", c["attempts"])
        self.assertGreaterEqual(float(row["since_submit_s"]), 0.0)
        self.assertFalse(js.finish(self.conn, j["id"], "w2", 1, "succeeded"))
        self.assertTrue(js.finish(self.conn, j["id"], "w1", 1, "succeeded", result={"type": "result"},
                                  policy="abc", replay="/x"))
        row = js.get_job(self.conn, j["id"])
        self.assertEqual((row["status"], row["policy_fingerprint"], row["result"]), ("succeeded", "abc",
                                                                                   {"type": "result"}))
        self.assertIsNotNone(row["started_at"])
        self.assertFalse(js.finish(self.conn, j["id"], "w1", 1, "failed"))  # already finished

    def test_retry_until_attempts_run_out(self):
        (j,) = self.add(1)
        for attempt in (1, 2):
            js.claim_next(self.conn, "w1")
            self.assertEqual(js.retry_or_fail(self.conn, j["id"], "w1", attempt, "actor died", 3), "queued")
        js.claim_next(self.conn, "w1")
        self.assertEqual(js.retry_or_fail(self.conn, j["id"], "w1", 3, "actor died", 3), "failed")
        row = js.get_job(self.conn, j["id"])
        self.assertEqual((row["attempts"], row["error"]), (3, "actor died"))
        self.assertIsNotNone(row["finished_at"])

    def test_crash_after_cancel_request_ends_cancelled(self):
        (j,) = self.add(1)
        js.claim_next(self.conn, "w1")
        js.request_cancel(self.conn, j["id"])
        self.assertEqual(js.retry_or_fail(self.conn, j["id"], "w1", 1, "actor died", 3), "cancelled")

    def test_stale_lease_is_reaped(self):
        a, b = self.add(2)
        js.claim_next(self.conn, "dead")
        js.claim_next(self.conn, "alive")
        self.age(a["id"], "heartbeat_at", 120)
        reaped = js.reap_stale(self.conn, lease_s=60, max_attempts=3)
        self.assertEqual([(r["id"], r["status"]) for r in reaped], [(a["id"], "queued")])
        self.assertIn("lease expired", js.get_job(self.conn, a["id"])["error"])
        self.assertEqual(js.get_job(self.conn, b["id"])["status"], "starting")
        # renewing keeps a job; a job renewed by its owner is not reaped
        self.age(b["id"], "heartbeat_at", 120)
        self.assertEqual(len(js.renew_leases(self.conn, "alive", [b["id"]])), 1)
        self.assertEqual(js.reap_stale(self.conn, lease_s=60, max_attempts=3), [])

    def test_reap_fails_after_last_attempt(self):
        (j,) = self.add(1)
        self.conn.execute("UPDATE jobs SET attempts = 2 WHERE id = %s", (j["id"],))
        js.claim_next(self.conn, "dead")                      # attempt 3
        self.age(j["id"], "heartbeat_at", 120)
        self.assertEqual(js.reap_stale(self.conn, 60, 3)[0]["status"], "failed")

    def test_expire_queued(self):
        a, b = self.add(2)
        self.age(a["id"], "queued_at", 700)
        self.assertEqual([r["id"] for r in js.expire_queued(self.conn, 600)], [a["id"]])
        self.assertEqual(js.get_job(self.conn, a["id"])["status"], "expired")
        self.assertEqual(js.get_job(self.conn, b["id"])["status"], "queued")

    def test_requeued_job_gets_its_full_waiting_time_again(self):
        """Submitted long ago, then handed back, retried or reaped: it must run again, not expire."""
        for how in ("release", "retry", "reap"):
            with self.subTest(how):
                reset(self.db_url, self.vk_url)
                (j,) = self.add(1)
                js.claim_next(self.conn, "w1")
                self.age(j["id"], "created_at", 700)
                self.age(j["id"], "queued_at", 700)
                if how == "release":
                    js.release_all(self.conn, "w1")
                elif how == "retry":
                    js.retry_or_fail(self.conn, j["id"], "w1", 1, "actor died", 3)
                else:
                    self.age(j["id"], "heartbeat_at", 120)
                    js.reap_stale(self.conn, 60, 3)
                self.assertEqual(js.expire_queued(self.conn, 600), [])
                self.assertEqual(js.get_job(self.conn, j["id"])["status"], "queued")

    def test_claim_clears_the_previous_error(self):
        (j,) = self.add(1)
        js.claim_next(self.conn, "w1")
        js.release_all(self.conn, "w1")
        self.assertIn("requeued", js.get_job(self.conn, j["id"])["error"])   # shown while it waits
        self.assertIsNone(js.claim_next(self.conn, "w2")["error"])           # gone once it runs again

    def test_cancel(self):
        a, b, c = self.add(3)
        self.assertEqual(js.request_cancel(self.conn, a["id"])["status"], "cancelled")   # queued: at once
        js.claim_next(self.conn, "w1")                                                   # claims b
        row = js.request_cancel(self.conn, b["id"])                                      # active: flagged
        self.assertEqual((row["status"], row["cancel_requested"]), ("starting", True))
        self.assertTrue(js.renew_leases(self.conn, "w1", [b["id"]])[0]["cancel_requested"])
        js.finish(self.conn, b["id"], "w1", 1, "cancelled")
        self.assertIsNone(js.request_cancel(self.conn, b["id"]))                         # finished

    def test_release_all_does_not_use_an_attempt(self):
        (j,) = self.add(1)
        js.claim_next(self.conn, "w1")
        self.assertEqual(len(js.release_all(self.conn, "w1")), 1)
        row = js.get_job(self.conn, j["id"])
        self.assertEqual((row["status"], row["attempts"]), ("queued", 0))

    def test_metrics_row(self):
        (j,) = self.add(1)
        js.claim_next(self.conn, "w1")
        js.mark_running(self.conn, j["id"], "w1", 1)
        js.record_metrics(self.conn, j["id"], True, 0.4, 2.0, 100, 50.0)
        js.record_metrics(self.conn, j["id"], False, 0.3, 1.0, 100, 100.0)   # upsert
        m = self.conn.execute("SELECT actor_cold, duration_s, queue_wait_s FROM job_metrics").fetchall()
        self.assertEqual(len(m), 1)
        self.assertEqual(m[0][:2], (False, 1.0))
        self.assertGreaterEqual(m[0][2], 0)


if __name__ == "__main__":
    unittest.main()
