"""The dispatcher: a long-running Ray driver that moves jobs from the PostgreSQL queue onto SimulationActors.

    python -m service.dispatcher.main

Each loop it:
  1. reads "started" events from Valkey (jobs:events) and marks those jobs running;
  2. claims queued jobs while it has free slots (SELECT ... FOR UPDATE SKIP LOCKED), handing each to a warm actor;
  3. collects finished actors and writes results;
  4. every heartbeat_s: renews its leases, takes back jobs whose dispatcher died, expires old queued jobs and
     keeps the warm pool at size;
  5. enforces the start timeout and the job time limit.

Rule for the "started" event (option A): a job becomes `running` only when its actor's started event arrives. If the
actor returns a result and no started event arrived for that attempt (after waiting event_grace_s), the event was
lost and the job is marked `failed`. A job that stays `starting` longer than start_timeout_s is also `failed`.

All queue state lives in PostgreSQL, so a restarted dispatcher loses nothing: jobs it owned are either handed back
on a clean shutdown or taken back by the lease check (by any dispatcher) after lease_s.
"""
import json
import logging
import os
import secrets
import signal
import socket
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import psycopg
import ray
import valkey
from prometheus_client import Counter, Gauge, Histogram, start_http_server
from ray.exceptions import GetTimeoutError, RayActorError, RayTaskError

from .. import jobstore as js
from ..migrate import upgrade
from ..replay_store import open_store
from ..settings import (EVENTS_CHANNEL, SERVICE, ServiceSettings, cancel_key, channel, focus_key, progress_key,
                        result_key, start_key)
from ..simcore.config import PROJECT_ROOT
from .executor import remove_partial_replays

log = logging.getLogger("dispatcher")

CLAIMED = Counter("sim_dispatcher_jobs_claimed_total", "Jobs claimed from the queue")
FINISHED = Counter("sim_dispatcher_jobs_finished_total", "Jobs this dispatcher finished, by final status", ["status"])
RETRIED = Counter("sim_dispatcher_jobs_retried_total", "Jobs handed back to the queue after a crash")
IN_FLIGHT = Gauge("sim_dispatcher_jobs_in_flight", "Jobs currently starting or running on this dispatcher")
IDLE = Gauge("sim_dispatcher_idle_actors", "Warm actors waiting for a job")
START_DELAY = Histogram("sim_dispatcher_start_delay_seconds", "Claim to started event",
                        buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120))
# What a user waits for. First attempts only: a retried job would count the crashed attempt as waiting.
WAIT_BUCKETS = (0.25, 0.5, 1, 2, 3, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 300, 600)
QUEUE_WAIT = Histogram("sim_dispatcher_queue_wait_seconds", "Submit to claim, first attempts", buckets=WAIT_BUCKETS)
FIRST_FRAME = Histogram("sim_dispatcher_time_to_first_frame_seconds",
                        "Submit to the first message a viewer gets, first attempts", buckets=WAIT_BUCKETS)


@dataclass
class InFlight:
    job: Dict
    actor: object
    ref: object
    cold: bool
    claimed: float = field(default_factory=time.monotonic)
    started: Optional[float] = None          # monotonic time of the started event
    cancel_seen: Optional[float] = None      # when the dispatcher first saw cancel_requested

    @property
    def key(self) -> str:
        return str(self.job["id"])

    @property
    def attempt(self) -> int:
        return int(self.job["attempts"])


CANCEL_GRACE_S = 5.0   # an actor that ignores a cancel request this long is killed


class Dispatcher:
    def __init__(self, settings: ServiceSettings = SERVICE):
        self.s = settings
        self.worker = f"{socket.gethostname()}-{os.getpid()}-{secrets.token_hex(3)}"
        self.vk = valkey.Valkey.from_url(settings.valkey_url)
        self.replays = open_store(settings.replay_store, settings.replay_dir)
        self.pubsub = None
        self._db: Optional[psycopg.Connection] = None
        self.inflight: Dict[str, InFlight] = {}
        self.idle: List[object] = []
        self.max_concurrent = 0
        self.stopping = False
        self._last_maint = 0.0

    # ------------------------------------------------------------------ connections
    @property
    def db(self) -> psycopg.Connection:
        if self._db is None or self._db.closed or self._db.broken:
            self._db = psycopg.connect(self.s.database_url, autocommit=True)
        return self._db

    def _subscribe(self):
        self.pubsub = self.vk.pubsub(ignore_subscribe_messages=True)
        self.pubsub.subscribe(EVENTS_CHANNEL)

    # ------------------------------------------------------------------ actors
    def _new_actor(self):
        from .actor import SimulationActor
        return SimulationActor.remote(self.s.valkey_url, str(self.s.replay_dir), str(self.s.model_path),
                                      self.s.key_ttl_s, self.s.replay_store)

    def _fill_pool(self):
        """Keep `warm_pool` idle actors, without exceeding max_concurrent actors in total."""
        while len(self.idle) < self.s.warm_pool and len(self.idle) + len(self.inflight) < self.max_concurrent:
            self.idle.append(self._new_actor())
        while len(self.idle) > self.s.warm_pool:
            ray.kill(self.idle.pop())
        IDLE.set(len(self.idle))

    def _kill(self, f: InFlight):
        self.inflight.pop(f.key, None)
        try:
            ray.kill(f.actor)
        except Exception:  # already gone
            pass

    # ------------------------------------------------------------------ messages to viewers
    def _end(self, job_id, status: str, error: Optional[str]):
        """Tell viewers a job ended without an actor result (failed, expired, cancelled by the dispatcher)."""
        msg = json.dumps({"type": "end", "job_id": str(job_id), "status": status, "error": error})
        self.vk.set(result_key(job_id), msg, ex=self.s.key_ttl_s)   # store first, then publish
        self.vk.publish(channel(job_id), msg)

    def _requeued(self, job_id, attempt: int, error: str):
        self.vk.publish(channel(job_id), json.dumps(
            {"type": "requeued", "job_id": str(job_id), "attempt": attempt, "error": error}))

    def _finish(self, f: InFlight, status: str, error: Optional[str] = None, out: Optional[Dict] = None):
        result = out.get("result") if out else None
        ok = js.finish(self.db, f.job["id"], self.worker, f.attempt, status, result=result, error=error,
                       policy=out.get("policy") if out else None,
                       replay=out.get("replay") if out and status == "succeeded" else None)
        if not ok:
            log.warning("job %s was no longer ours when it finished (%s)", f.key, status)
            return
        FINISHED.labels(status).inc()
        if out:
            r = out.get("result") or {}
            js.record_metrics(self.db, f.job["id"], f.cold, out.get("time_to_first_frame_s"), out.get("duration_s"),
                              r.get("steps"), r.get("batch_steps_per_s"))
        log.info("job %s %s%s", f.key, status, f": {error}" if error else "")

    def _crashed(self, f: InFlight, error: str):
        new = js.retry_or_fail(self.db, f.job["id"], self.worker, f.attempt, error, self.s.max_attempts)
        remove_partial_replays(self.s.replay_dir, f.key)
        if new == "queued":
            RETRIED.inc()
            self._requeued(f.key, f.attempt, error)
            log.warning("job %s attempt %d crashed (%s); requeued", f.key, f.attempt, error)
        elif new:
            FINISHED.labels(new).inc()
            self._end(f.key, new, error)
            log.error("job %s attempt %d crashed (%s); %s", f.key, f.attempt, error, new)

    # ------------------------------------------------------------------ loop steps
    def _drain_events(self, wait_s: float = 0.0):
        deadline = time.monotonic() + wait_s
        while True:
            msg = self.pubsub.get_message(timeout=max(0.0, deadline - time.monotonic()))
            if msg is None:
                if time.monotonic() >= deadline:
                    return
                continue
            try:
                ev = json.loads(msg["data"])
            except (TypeError, ValueError):
                continue
            f = self.inflight.get(str(ev.get("job_id")))
            if ev.get("event") != "started" or f is None or int(ev.get("attempt", -1)) != f.attempt:
                continue   # another dispatcher's job, or an old attempt
            if f.started is None:
                f.started = time.monotonic()
                START_DELAY.observe(f.started - f.claimed)
                row = js.mark_running(self.db, f.job["id"], self.worker, f.attempt)
                if row is not None and f.attempt == 1:
                    FIRST_FRAME.observe(float(row["since_submit_s"]))

    def _claim(self):
        while not self.stopping and len(self.inflight) < self.max_concurrent:
            row = js.claim_next(self.db, self.worker)
            if row is None:
                return
            CLAIMED.inc()
            if row["attempts"] == 1:
                QUEUE_WAIT.observe((row["claimed_at"] - row["created_at"]).total_seconds())
            job_id = str(row["id"])
            # Clear keys from an earlier attempt; the cancel key is left alone (the user may have just set it).
            self.vk.delete(start_key(job_id), result_key(job_id), progress_key(job_id), focus_key(job_id))
            cold = not self.idle
            actor = self._new_actor() if cold else self.idle.pop()
            job = {"id": job_id, "layout": row["layout"], "team_size": row["team_size"],
                   "episodes": row["episodes"], "seed": row["seed"], "attempt": row["attempts"]}
            self.inflight[job_id] = InFlight(job=row, actor=actor, ref=actor.run.remote(job), cold=cold)
            log.info("job %s claimed (attempt %d, L%d N=%d x%d, %s actor)", job_id, row["attempts"], row["layout"],
                     row["team_size"], row["episodes"], "new" if cold else "warm")

    def _collect(self, timeout: float):
        if not self.inflight:
            time.sleep(timeout)
            return
        by_ref = {f.ref: f for f in self.inflight.values()}
        ready, _ = ray.wait(list(by_ref), num_returns=len(by_ref), timeout=timeout)
        for ref in ready:
            f = by_ref[ref]
            if f.key not in self.inflight:
                continue
            try:
                out = ray.get(ref)
            except RayActorError as e:          # the actor process died: retry the job on another actor
                self.inflight.pop(f.key, None)
                self._crashed(f, f"actor died: {type(e).__name__}")
                continue
            except RayTaskError as e:           # the job raised: a bug or bad input, so retrying will not help
                self.inflight.pop(f.key, None)
                self.idle.append(f.actor)
                remove_partial_replays(self.s.replay_dir, f.key)
                err = str(e.cause if getattr(e, "cause", None) else e).splitlines()[-1][:500]
                self._finish(f, "failed", error=f"job raised: {err}")
                self._end(f.key, "failed", f"job raised: {err}")
                continue
            if f.started is None:
                self._drain_events(self.s.event_grace_s)   # the event may still be on its way
            self.inflight.pop(f.key, None)
            self.idle.append(f.actor)
            if f.started is None:
                err = "started event lost: the actor finished but its started event never arrived"
                if out.get("replay"):   # failed jobs keep no replay
                    try:
                        self.replays.delete(out["replay"])
                    except Exception:
                        log.exception("job %s: its replay %s could not be removed", f.key, out["replay"])
                self._finish(f, "failed", error=err, out=out)
                self._end(f.key, "failed", err)
                continue
            status = (out.get("result") or {}).get("status", "failed")
            self._finish(f, status, error="cancelled by user" if status == "cancelled" else None, out=out)
        IN_FLIGHT.set(len(self.inflight))

    def _timeouts(self):
        now = time.monotonic()
        for f in list(self.inflight.values()):
            if f.started is None and now - f.claimed > self.s.start_timeout_s:
                self._kill(f)
                remove_partial_replays(self.s.replay_dir, f.key)
                err = f"did not start within {self.s.start_timeout_s:g} s"
                self._finish(f, "failed", error=err)
                self._end(f.key, "failed", err)
            elif f.started is not None and now - f.started > self.s.job_time_limit_s:
                self._kill(f)
                remove_partial_replays(self.s.replay_dir, f.key)
                err = f"time limit of {self.s.job_time_limit_s:g} s exceeded"
                self._finish(f, "failed", error=err)
                self._end(f.key, "failed", err)
            elif f.cancel_seen is not None and now - f.cancel_seen > CANCEL_GRACE_S:
                self._kill(f)
                remove_partial_replays(self.s.replay_dir, f.key)
                self._finish(f, "cancelled", error="cancelled by user (actor stopped)")
                self._end(f.key, "cancelled", "cancelled by user")

    def _maintenance(self):
        now = time.monotonic()
        if now - self._last_maint < self.s.heartbeat_s:
            return
        self._last_maint = now
        # 1. Renew our leases. A job missing from the answer was taken from us (we stalled past the lease).
        rows = {str(r["id"]): r for r in js.renew_leases(self.db, self.worker, list(self.inflight))}
        for key, f in list(self.inflight.items()):
            r = rows.get(key)
            if r is None:
                log.warning("lost the lease on job %s; stopping its actor", key)
                self._kill(f)
            elif r["cancel_requested"]:
                self.vk.set(cancel_key(key), "1", ex=self.s.key_ttl_s)   # in case the API's key was lost
                if f.cancel_seen is None:
                    f.cancel_seen = now
        # 2. Take back jobs from dispatchers that stopped renewing; 3. expire jobs that waited too long.
        for r in js.reap_stale(self.db, self.s.lease_s, self.s.max_attempts):
            remove_partial_replays(self.s.replay_dir, r["id"])
            if r["status"] == "queued":
                RETRIED.inc()
                self._requeued(r["id"], r["attempts"], "lease expired")
            else:
                self._end(r["id"], r["status"], "lease expired")
            log.warning("job %s: lease expired -> %s", r["id"], r["status"])
        for r in js.expire_queued(self.db, self.s.queue_expiry_s):
            self._end(r["id"], "expired", f"waited in the queue longer than {self.s.queue_expiry_s:g} s")
            log.info("job %s expired in the queue", r["id"])
        self._fill_pool()
        IN_FLIGHT.set(len(self.inflight))

    # ------------------------------------------------------------------ run
    def start(self):
        upgrade(self.s.database_url)
        self._subscribe()
        if self.s.ray_address:
            ray.init(address=self.s.ray_address)
        else:
            # Local Ray: workers inherit this process's environment. Do not pass a runtime_env here: with one, Ray
            # starts workers through `bash -c "exec <python> ..."` without quoting, which breaks when the project
            # path contains a space (for example "Humanitarians AI").
            paths = [str(PROJECT_ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
            os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
            ray.init()
        self.max_concurrent = self.s.max_concurrent or int(ray.cluster_resources().get("CPU", 1))
        self.s.replay_dir.mkdir(parents=True, exist_ok=True)
        self._fill_pool()
        try:
            ray.get([a.ready.remote() for a in self.idle], timeout=120)
        except GetTimeoutError:
            if not self.s.ray_address:   # locally nothing can be pending for capacity: the actors are broken
                ray.shutdown()
                raise RuntimeError("Ray actors did not start within 120 s; look for (raylet) errors above")
            log.warning("warm actors still loading after 120 s (the cluster may be scaling up); continuing")
        log.info("dispatcher %s ready: up to %d jobs at once, %d warm actors", self.worker, self.max_concurrent,
                 len(self.idle))

    def step(self):
        self._drain_events()
        self._maintenance()
        self._timeouts()
        self._claim()
        self._collect(timeout=0.1 if self.inflight else self.s.poll_s)

    def shutdown(self):
        """Hand our jobs back to the queue without using up an attempt, then stop the actors."""
        try:
            released = js.release_all(self.db, self.worker)
            for r in released:
                self._requeued(r["id"], 0, "dispatcher shut down")
            log.info("released %d job(s) back to the queue", len(released))
        finally:
            for f in list(self.inflight.values()):
                self._kill(f)
            for a in self.idle:
                ray.kill(a)
            self.idle.clear()
            ray.shutdown()

    def run_forever(self):
        def stop(*_):
            self.stopping = True
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        self.start()
        try:
            while not self.stopping:
                try:
                    self.step()
                except (psycopg.OperationalError, valkey.exceptions.ConnectionError) as e:
                    log.error("lost a connection (%s); retrying in 2 s", e)
                    if self._db is not None:
                        self._db.close()
                    self._db = None
                    time.sleep(2)
                    try:
                        self._subscribe()
                    except valkey.exceptions.ConnectionError:
                        pass
        finally:
            self.shutdown()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    start_http_server(SERVICE.dispatcher_metrics_port)
    Dispatcher().run_forever()


if __name__ == "__main__":
    main()
