"""The job store and queue in PostgreSQL.

All SQL lives here. The dispatcher calls the functions below with a sync psycopg connection in autocommit mode; the
API runs the same SQL constants with an async connection. Every state change is a single UPDATE guarded by the
expected current state (and, for the dispatcher, by its worker_id and the attempt number), so two processes can
never move one job in conflicting directions.

State machine (see service/contracts.md):

    queued --claim--> starting --started event--> running --result--> succeeded | cancelled
       |                 |                           |
       |                 +-- start timeout, or result without a started event --> failed
       |                 +-- actor died / lease lost --> queued (attempts left) or failed
       +-- waited too long --> expired               +-- time limit --> failed
       +-- cancel --> cancelled                      +-- actor died / lease lost --> queued or failed
"""
from typing import Dict, List, Optional, Sequence

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

JOB_COLUMNS = """id, status, layout, team_size, episodes, seed, attempts, cancel_requested, created_at, claimed_at,
                 started_at, finished_at, policy_fingerprint, error, result, replay_path"""

# ------------------------------------------------------------------ API side
# Insert only while the queue is below its limit; no row back means the queue is full.
INSERT_JOB = f"""
INSERT INTO jobs (layout, team_size, episodes, seed)
SELECT %(layout)s, %(team_size)s, %(episodes)s, %(seed)s
WHERE (SELECT count(*) FROM jobs WHERE status = 'queued') < %(max_queue)s
RETURNING {JOB_COLUMNS}"""

# 1 = next to be claimed: jobs are claimed in the order of created_at (CLAIM_NEXT). NULL once a job has left the queue.
QUEUE_POSITION = """CASE WHEN status = 'queued' THEN
    (SELECT count(*) + 1 FROM jobs q WHERE q.status = 'queued' AND q.created_at < jobs.created_at) END AS queue_position"""

GET_JOB = f"SELECT {JOB_COLUMNS}, {QUEUE_POSITION} FROM jobs WHERE id = %(id)s"

LIST_JOBS = f"""
SELECT {JOB_COLUMNS}, {QUEUE_POSITION} FROM jobs
WHERE (%(status)s::text IS NULL OR status = %(status)s)
ORDER BY created_at DESC LIMIT %(limit)s"""

# Queued jobs are cancelled at once; active jobs get a flag, and the actor stops at its next step.
CANCEL_QUEUED = f"""
UPDATE jobs SET status = 'cancelled', cancel_requested = true, finished_at = now(), error = 'cancelled by user'
WHERE id = %(id)s AND status = 'queued' RETURNING {JOB_COLUMNS}"""
FLAG_CANCEL = f"""
UPDATE jobs SET cancel_requested = true
WHERE id = %(id)s AND status IN ('starting', 'running') RETURNING {JOB_COLUMNS}"""

COUNT_BY_STATUS = "SELECT status, count(*) AS n FROM jobs GROUP BY status"

# ------------------------------------------------------------------ dispatcher side
CLAIM_NEXT = f"""
UPDATE jobs SET status = 'starting', attempts = attempts + 1, claimed_at = now(), heartbeat_at = now(),
                started_at = NULL, worker_id = %(worker)s, error = NULL
WHERE id = (SELECT id FROM jobs WHERE status = 'queued' ORDER BY created_at
            FOR UPDATE SKIP LOCKED LIMIT 1)
RETURNING {JOB_COLUMNS}"""

MARK_RUNNING = """
UPDATE jobs SET status = 'running', started_at = now(), heartbeat_at = now()
WHERE id = %(id)s AND status = 'starting' AND worker_id = %(worker)s AND attempts = %(attempt)s
RETURNING id, extract(epoch FROM started_at - created_at) AS since_submit_s"""

RENEW_LEASES = """
UPDATE jobs SET heartbeat_at = now()
WHERE id = ANY(%(ids)s) AND worker_id = %(worker)s AND status IN ('starting', 'running')
RETURNING id, cancel_requested"""

FINISH = """
UPDATE jobs SET status = %(status)s, finished_at = now(), heartbeat_at = NULL, result = %(result)s,
                error = %(error)s, policy_fingerprint = coalesce(%(policy)s, policy_fingerprint),
                replay_path = %(replay)s
WHERE id = %(id)s AND worker_id = %(worker)s AND attempts = %(attempt)s AND status IN ('starting', 'running')
RETURNING id"""

# After a crash: back to the queue while attempts are left, otherwise failed (cancelled if the user asked).
RETRY_OR_FAIL = """
UPDATE jobs SET status = CASE WHEN cancel_requested THEN 'cancelled'
                              WHEN attempts < %(max_attempts)s THEN 'queued' ELSE 'failed' END,
                finished_at = CASE WHEN attempts < %(max_attempts)s AND NOT cancel_requested THEN NULL ELSE now() END,
                queued_at = CASE WHEN attempts < %(max_attempts)s AND NOT cancel_requested THEN now() ELSE queued_at END,
                error = %(error)s, worker_id = NULL, heartbeat_at = NULL
WHERE id = %(id)s AND worker_id = %(worker)s AND attempts = %(attempt)s AND status IN ('starting', 'running')
RETURNING id, status"""

# Jobs whose owner stopped renewing the lease (its dispatcher died). Safe to run from any dispatcher.
REAP_STALE = """
UPDATE jobs SET status = CASE WHEN cancel_requested THEN 'cancelled'
                              WHEN attempts < %(max_attempts)s THEN 'queued' ELSE 'failed' END,
                finished_at = CASE WHEN attempts < %(max_attempts)s AND NOT cancel_requested THEN NULL ELSE now() END,
                queued_at = CASE WHEN attempts < %(max_attempts)s AND NOT cancel_requested THEN now() ELSE queued_at END,
                error = 'lease expired: dispatcher ' || coalesce(worker_id, '?') || ' stopped renewing it',
                worker_id = NULL, heartbeat_at = NULL
WHERE status IN ('starting', 'running') AND heartbeat_at < now() - make_interval(secs => %(lease_s)s)
RETURNING id, status, attempts"""

# Counts from queued_at (the last time the job entered the queue), not from when it was submitted.
EXPIRE_QUEUED = """
UPDATE jobs SET status = 'expired', finished_at = now(),
                error = 'waited in the queue longer than ' || %(expiry_s)s || ' s'
WHERE status = 'queued' AND queued_at < now() - make_interval(secs => %(expiry_s)s)
RETURNING id"""

# Graceful shutdown: hand this dispatcher's jobs back without using up an attempt.
RELEASE_ALL = """
UPDATE jobs SET status = 'queued', attempts = greatest(attempts - 1, 0), worker_id = NULL, heartbeat_at = NULL,
                started_at = NULL, queued_at = now(), error = 'dispatcher shut down; job requeued'
WHERE worker_id = %(worker)s AND status IN ('starting', 'running')
RETURNING id"""

RECORD_METRICS = """
INSERT INTO job_metrics (job_id, attempts, queue_wait_s, start_delay_s, actor_cold, time_to_first_frame_s,
                         duration_s, steps, batch_steps_per_s)
SELECT j.id, j.attempts, extract(epoch FROM j.claimed_at - j.created_at),
       extract(epoch FROM j.started_at - j.claimed_at), %(cold)s, %(ttff)s, %(duration)s, %(steps)s, %(sps)s
FROM jobs j WHERE j.id = %(id)s
ON CONFLICT (job_id) DO UPDATE SET attempts = EXCLUDED.attempts, queue_wait_s = EXCLUDED.queue_wait_s,
    start_delay_s = EXCLUDED.start_delay_s, actor_cold = EXCLUDED.actor_cold,
    time_to_first_frame_s = EXCLUDED.time_to_first_frame_s, duration_s = EXCLUDED.duration_s,
    steps = EXCLUDED.steps, batch_steps_per_s = EXCLUDED.batch_steps_per_s, recorded_at = now()"""


# ------------------------------------------------------------------ sync helpers (dispatcher, tests)
def _one(conn, sql: str, params: Dict) -> Optional[Dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        return cur.fetchone()


def _all(conn, sql: str, params: Dict) -> List[Dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        return cur.fetchall()


def insert_job(conn, layout: int, team_size: int, episodes: int, seed: int, max_queue: int) -> Optional[Dict]:
    return _one(conn, INSERT_JOB, dict(layout=layout, team_size=team_size, episodes=episodes, seed=seed,
                                       max_queue=max_queue))


def get_job(conn, job_id) -> Optional[Dict]:
    return _one(conn, GET_JOB, dict(id=job_id))


def claim_next(conn, worker: str) -> Optional[Dict]:
    return _one(conn, CLAIM_NEXT, dict(worker=worker))


def mark_running(conn, job_id, worker: str, attempt: int) -> Optional[Dict]:
    """The job's id and since_submit_s (submit -> started, by the database's clock); None if it is not ours."""
    return _one(conn, MARK_RUNNING, dict(id=job_id, worker=worker, attempt=attempt))


def renew_leases(conn, worker: str, ids: Sequence) -> List[Dict]:
    if not ids:
        return []
    return _all(conn, RENEW_LEASES, dict(ids=list(ids), worker=worker))


def finish(conn, job_id, worker: str, attempt: int, status: str, result: Optional[Dict] = None,
           error: Optional[str] = None, policy: Optional[str] = None, replay: Optional[str] = None) -> bool:
    return _one(conn, FINISH, dict(id=job_id, worker=worker, attempt=attempt, status=status,
                                   result=Jsonb(result) if result is not None else None, error=error,
                                   policy=policy, replay=replay)) is not None


def retry_or_fail(conn, job_id, worker: str, attempt: int, error: str, max_attempts: int) -> Optional[str]:
    """Returns the new status ('queued' or 'failed'), or None if the job was no longer ours."""
    row = _one(conn, RETRY_OR_FAIL, dict(id=job_id, worker=worker, attempt=attempt, error=error,
                                         max_attempts=max_attempts))
    return row["status"] if row else None


def reap_stale(conn, lease_s: float, max_attempts: int) -> List[Dict]:
    return _all(conn, REAP_STALE, dict(lease_s=lease_s, max_attempts=max_attempts))


def expire_queued(conn, expiry_s: float) -> List[Dict]:
    return _all(conn, EXPIRE_QUEUED, dict(expiry_s=expiry_s))


def release_all(conn, worker: str) -> List[Dict]:
    return _all(conn, RELEASE_ALL, dict(worker=worker))


def request_cancel(conn, job_id) -> Optional[Dict]:
    """Cancel a queued job, or flag an active one. None: the job is unknown or already finished."""
    return _one(conn, CANCEL_QUEUED, dict(id=job_id)) or _one(conn, FLAG_CANCEL, dict(id=job_id))


def record_metrics(conn, job_id, cold: Optional[bool], ttff: Optional[float], duration: Optional[float],
                   steps: Optional[int], sps: Optional[float]) -> None:
    with conn.cursor() as cur:
        cur.execute(RECORD_METRICS, dict(id=job_id, cold=cold, ttff=ttff, duration=duration, steps=steps, sps=sps))
