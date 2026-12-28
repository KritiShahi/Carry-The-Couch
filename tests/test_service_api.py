"""The FastAPI app against real PostgreSQL and Valkey: validation, the queue limit, reading and listing jobs,
cancellation, health, metrics and the WebSocket stream. Skipped when Docker is not running."""
import json
import socket
import sys
import time
import unittest
import urllib.request
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import valkey  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from service.settings import (ServiceSettings, cancel_key, channel, focus_key, progress_key, result_key,  # noqa: E402
                              start_key)
from service_infra import infra, reset  # noqa: E402

GOOD = {"layout": 4, "team_size": 8, "episodes": 10}


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from service.api.app import create_app
        cls.db_url, cls.vk_url = infra()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        cls.metrics_url = f"http://127.0.0.1:{port}/metrics"
        cls.settings = ServiceSettings(database_url=cls.db_url, valkey_url=cls.vk_url, max_queue=3,
                                       api_metrics_port=port, api_metrics_refresh_s=0.1)
        cls.client_cm = TestClient(create_app(cls.settings))
        cls.client = cls.client_cm.__enter__()
        cls.vk = valkey.Valkey.from_url(cls.vk_url)

    @classmethod
    def tearDownClass(cls):
        cls.client_cm.__exit__(None, None, None)

    def setUp(self):
        reset(self.db_url, self.vk_url)

    def metrics(self) -> str:
        return urllib.request.urlopen(self.metrics_url, timeout=5).read().decode()

    def submit(self, body=GOOD):
        return self.client.post("/jobs", json=body)

    def test_submit_and_read(self):
        r = self.submit()
        self.assertEqual(r.status_code, 201, r.text)
        job = r.json()
        self.assertEqual((job["status"], job["layout"], job["attempts"]), ("queued", 4, 0))
        self.assertIsInstance(job["seed"], int)          # chosen by the server
        got = self.client.get(f"/jobs/{job['id']}").json()
        self.assertEqual(got["id"], job["id"])
        self.assertEqual(self.submit({**GOOD, "seed": 42}).json()["seed"], 42)

    def test_validation(self):
        for bad in ({**GOOD, "layout": 6}, {**GOOD, "team_size": 13}, {**GOOD, "team_size": 1},
                    {**GOOD, "episodes": 21}, {**GOOD, "episodes": 0}, {"layout": 1}):
            self.assertEqual(self.submit(bad).status_code, 422, bad)
        self.assertEqual(self.submit({"layout": 1, "team_size": 6, "episodes": 50}).status_code, 201)

    def test_queue_limit(self):
        for _ in range(3):
            self.assertEqual(self.submit().status_code, 201)
        r = self.submit()
        self.assertEqual(r.status_code, 429)
        self.assertIn("Retry-After", r.headers)

    def test_unknown_job(self):
        self.assertEqual(self.client.get(f"/jobs/{uuid.uuid4()}").status_code, 404)
        self.assertEqual(self.client.post(f"/jobs/{uuid.uuid4()}/cancel").status_code, 404)
        self.assertEqual(self.client.get("/jobs/not-a-uuid").status_code, 422)

    def test_list_by_status(self):
        ids = [self.submit().json()["id"] for _ in range(3)]
        self.client.post(f"/jobs/{ids[0]}/cancel")
        self.assertEqual(len(self.client.get("/jobs").json()["jobs"]), 3)
        queued = self.client.get("/jobs", params={"status": "queued"}).json()["jobs"]
        self.assertEqual(sorted(j["id"] for j in queued), sorted(ids[1:]))
        self.assertEqual(self.client.get("/jobs", params={"status": "nope"}).status_code, 422)

    def test_cancel_queued_and_conflict(self):
        jid = self.submit().json()["id"]
        r = self.client.post(f"/jobs/{jid}/cancel")
        self.assertEqual((r.status_code, r.json()["status"]), (202, "cancelled"))
        self.assertEqual(json.loads(self.vk.get(result_key(jid)))["status"], "cancelled")
        self.assertEqual(self.client.post(f"/jobs/{jid}/cancel").status_code, 409)

    def test_cancel_running_sets_flag_and_key(self):
        import psycopg
        jid = self.submit().json()["id"]
        with psycopg.connect(self.db_url, autocommit=True) as c:
            c.execute("UPDATE jobs SET status = 'running', worker_id = 'w', attempts = 1 WHERE id = %s", (jid,))
        r = self.client.post(f"/jobs/{jid}/cancel")
        self.assertEqual((r.status_code, r.json()["status"], r.json()["cancel_requested"]), (202, "running", True))
        self.assertTrue(self.vk.exists(cancel_key(jid)))

    def test_queue_position(self):
        ids = [self.submit().json()["id"] for _ in range(3)]
        position = lambda jid: self.client.get(f"/jobs/{jid}").json()["queue_position"]
        self.assertEqual([position(i) for i in ids], [1, 2, 3])
        self.client.post(f"/jobs/{ids[0]}/cancel")
        self.assertEqual([position(i) for i in ids], [None, 1, 2])
        listed = {j["id"]: j["queue_position"] for j in self.client.get("/jobs").json()["jobs"]}
        self.assertEqual([listed[i] for i in ids], [None, 1, 2])

    def test_config_matches_validation(self):
        c = self.client.get("/config").json()
        self.assertEqual((c["layouts"], c["min_team"], c["max_team"]), ([1, 2, 3, 4, 5], 2, 12))
        for cap in c["episode_caps"]:
            body = {"layout": 1, "team_size": cap["max_team_size"], "episodes": cap["max_episodes"]}
            self.assertEqual(self.submit(body).status_code, 201)
            self.assertEqual(self.submit({**body, "episodes": body["episodes"] + 1}).status_code, 422)

    def test_focus(self):
        import psycopg
        jid = self.submit().json()["id"]
        focus = lambda episode, job=jid: self.client.post(f"/jobs/{job}/focus", json={"episode": episode}).status_code
        self.assertEqual(focus(3), 409)                  # still queued
        with psycopg.connect(self.db_url, autocommit=True) as c:
            c.execute("UPDATE jobs SET status = 'running' WHERE id = %s", (jid,))
        self.assertEqual(focus(3), 202)
        self.assertEqual(self.vk.get(focus_key(jid)), b"3")
        self.assertEqual((focus(10), focus(-1)), (422, 422))   # episodes 0 to 9
        self.assertEqual(self.vk.get(focus_key(jid)), b"3")
        self.assertEqual(focus(0, uuid.uuid4()), 404)

    def test_progress_shown_for_active_jobs(self):
        import psycopg
        jid = self.submit().json()["id"]
        with psycopg.connect(self.db_url, autocommit=True) as c:
            c.execute("UPDATE jobs SET status = 'running' WHERE id = %s", (jid,))
        self.vk.set(progress_key(jid), json.dumps({"episodes_done": 3, "successes": 2, "t": 4.5}))
        self.assertEqual(self.client.get(f"/jobs/{jid}").json()["progress"]["episodes_done"], 3)

    def test_health_ready_metrics(self):
        self.assertEqual(self.client.get("/healthz").json(), {"ok": True})
        self.assertEqual(self.client.get("/readyz").json(), {"database": "ok", "valkey": "ok"})
        self.submit()
        deadline = time.monotonic() + 5
        while "sim_queue_length 1.0" not in self.metrics() and time.monotonic() < deadline:
            time.sleep(0.05)
        text = self.metrics()
        self.assertIn('sim_queue_length 1.0', text)
        self.assertIn('sim_api_requests_total{method="POST",route="/jobs",status="201"}', text)

    def test_metrics_are_not_on_the_api_port(self):
        self.assertEqual(self.client.get("/metrics").status_code, 404)

    # ------------------------------------------------------------------ WebSocket
    def test_stream_live_frames_then_result(self):
        jid = self.submit().json()["id"]
        self.vk.set(start_key(jid), json.dumps({"type": "start", "job_id": jid}))
        with self.client.websocket_connect(f"/jobs/{jid}/stream") as ws:
            self.assertEqual(json.loads(ws.receive_text())["type"], "start")   # sent after subscribing
            self.vk.publish(channel(jid), json.dumps({"type": "frame", "seq": 1}))
            self.vk.publish(channel(jid), json.dumps({"type": "result", "status": "succeeded"}))
            self.assertEqual(json.loads(ws.receive_text())["seq"], 1)
            self.assertEqual(json.loads(ws.receive_text())["type"], "result")

    def test_stream_late_viewer_gets_stored_result(self):
        jid = self.submit().json()["id"]
        self.vk.set(start_key(jid), json.dumps({"type": "start", "job_id": jid}))
        self.vk.set(result_key(jid), json.dumps({"type": "result", "status": "succeeded"}))
        with self.client.websocket_connect(f"/jobs/{jid}/stream") as ws:
            self.assertEqual(json.loads(ws.receive_text())["type"], "start")
            self.assertEqual(json.loads(ws.receive_text())["type"], "result")

    def test_stream_falls_back_to_postgres_when_keys_expired(self):
        jid = self.submit().json()["id"]
        self.client.post(f"/jobs/{jid}/cancel")
        self.vk.delete(result_key(jid))
        with self.client.websocket_connect(f"/jobs/{jid}/stream") as ws:
            msg = json.loads(ws.receive_text())
        self.assertEqual((msg["type"], msg["status"]), ("end", "cancelled"))

    def test_viewer_who_leaves_a_queued_job_is_released(self):
        viewers = lambda: next(float(line.split()[1]) for line in self.metrics().splitlines()
                               if line.startswith("sim_api_stream_viewers "))
        jid = self.submit().json()["id"]
        before = viewers()
        with self.client.websocket_connect(f"/jobs/{jid}/stream"):
            deadline = time.monotonic() + 5
            while viewers() != before + 1 and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(viewers(), before + 1)
        deadline = time.monotonic() + 5
        while viewers() != before and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(viewers(), before)

    def test_stream_unknown_job_closes(self):
        from starlette.websockets import WebSocketDisconnect
        with self.assertRaises(WebSocketDisconnect) as cm:
            with self.client.websocket_connect(f"/jobs/{uuid.uuid4()}/stream") as ws:
                ws.receive_text()
        self.assertEqual(cm.exception.code, 4404)


if __name__ == "__main__":
    unittest.main()
