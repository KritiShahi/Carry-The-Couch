"""JobExecutor: runs one job with SimulationRunner and sends its messages to Valkey. No Ray code, so tests can
drive it directly; service/dispatcher/actor.py wraps it in a Ray actor.

For each job it:
  1. stores the start message under job:{id}:start (for late viewers), publishes it on job:{id}, then publishes
     {"event": "started"} on jobs:events so the dispatcher can mark the job running;
  2. publishes every frame on job:{id} and keeps job:{id}:progress current;
  3. stores the result under job:{id}:result BEFORE publishing it, so a viewer that subscribes just after the
     result went out still finds it;
  4. writes every message to a partial replay file, msgpack + zstd, and stores it only when the job succeeds
     (service/replay_store.py). A replay that cannot be stored is logged; the job still succeeds;
  5. stops between steps when job:{id}:cancel is set, and streams the episode named in job:{id}:focus.
"""
import json
import logging
import time
from pathlib import Path
from typing import Dict, Optional

import msgpack
import zstandard

from ..replay_store import LocalReplays
from ..settings import EVENTS_CHANNEL, cancel_key, channel, focus_key, progress_key, result_key, start_key
from ..simcore import JobRequest, SimulationRunner
from ..simcore.policy import ServingPolicy

log = logging.getLogger(__name__)
CANCEL_CHECK_S = 0.2   # look for a cancel request at most this often (well inside the 1 s target)
FOCUS_CHECK_S = 0.2    # the same for a request to watch another episode


def partial_replay_path(replay_dir: Path, job_id, attempt: int) -> Path:
    return Path(replay_dir) / f"{job_id}.a{attempt}.partial"


def remove_partial_replays(replay_dir: Path, job_id) -> int:
    """Delete every partial replay of a job (left by a crashed or cancelled attempt)."""
    n = 0
    for p in Path(replay_dir).glob(f"{job_id}.a*.partial"):
        p.unlink(missing_ok=True)
        n += 1
    return n


def read_replay(path: Path):
    """All messages of a finished job's replay, in order."""
    with open(path, "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as r:
        return list(msgpack.Unpacker(r, raw=False))


class JobExecutor:
    def __init__(self, valkey, policy: ServingPolicy, replay_dir: Path, key_ttl_s: int = 3600, store=None):
        self.vk = valkey
        self.policy = policy
        self.replay_dir = Path(replay_dir)            # partial files, always local
        self.store = store or LocalReplays(replay_dir)
        self.key_ttl_s = key_ttl_s
        self.jobs_run = 0

    def _stop_check(self, job_id):
        last = [0.0]
        key = cancel_key(job_id)

        def should_stop() -> bool:
            now = time.monotonic()
            if now - last[0] < CANCEL_CHECK_S:
                return False
            last[0] = now
            return bool(self.vk.exists(key))
        return should_stop

    def _focus_check(self, job_id):
        last = [0.0]
        key = focus_key(job_id)

        def pick_focus() -> Optional[int]:
            now = time.monotonic()
            if now - last[0] < FOCUS_CHECK_S:
                return None
            last[0] = now
            raw = self.vk.get(key)
            return int(raw) if raw is not None else None
        return pick_focus

    def run(self, job: Dict) -> Dict:
        """job: {id, layout, team_size, episodes, seed, attempt}. Returns the result and timings."""
        t_call = time.perf_counter()
        job_id, attempt = str(job["id"]), int(job["attempt"])
        req = JobRequest(layout=job["layout"], team_size=job["team_size"], episodes=job["episodes"],
                         seed=job["seed"])
        runner = SimulationRunner(req, self.policy, job_id=job_id, should_stop=self._stop_check(job_id),
                                  pick_focus=self._focus_check(job_id))
        ch, ttl = channel(job_id), self.key_ttl_s
        self.replay_dir.mkdir(parents=True, exist_ok=True)
        partial = partial_replay_path(self.replay_dir, job_id, attempt)
        ttff: Optional[float] = None
        result: Optional[Dict] = None
        try:
            with open(partial, "wb") as f, zstandard.ZstdCompressor(level=3).stream_writer(f) as z:
                for msg in runner.run():
                    msg["attempt"] = attempt
                    z.write(msgpack.packb(msg, use_bin_type=True))
                    data = json.dumps(msg, separators=(",", ":"))
                    kind = msg["type"]
                    if kind == "frame":
                        self.vk.publish(ch, data)
                        if "status" in msg:
                            self.vk.set(progress_key(job_id), json.dumps(
                                {"episodes_done": msg["episodes_done"], "successes": msg["successes"],
                                 "t": msg["t"]}), ex=ttl)
                    elif kind == "start":
                        self.vk.set(start_key(job_id), data, ex=ttl)
                        self.vk.publish(ch, data)
                        self.vk.publish(EVENTS_CHANNEL, json.dumps(
                            {"event": "started", "job_id": job_id, "attempt": attempt}))
                        ttff = time.perf_counter() - t_call
                    elif kind == "result":
                        result = msg
                        self.vk.set(result_key(job_id), data, ex=ttl)   # store first, then publish
                        self.vk.set(progress_key(job_id), json.dumps(
                            {"episodes_done": msg["episodes"] - msg["unfinished"], "successes": msg["successes"],
                             "t": round(msg["steps"] * runner.settings.dt, 3)}), ex=ttl)
                        self.vk.publish(ch, data)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        self.jobs_run += 1

        final: Optional[str] = None
        if result is not None and result["status"] == "succeeded":
            try:
                final = self.store.save(partial, job_id)
            except Exception:       # viewers already have the result, so a lost replay must not fail the job
                log.exception("job %s: its replay could not be stored", job_id)
        partial.unlink(missing_ok=True)
        return {"result": result, "replay": final, "policy": self.policy.fingerprint,
                "time_to_first_frame_s": round(ttff, 3) if ttff is not None else None,
                "duration_s": round(time.perf_counter() - t_call, 3)}
