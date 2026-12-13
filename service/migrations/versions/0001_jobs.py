"""jobs and job_metrics

Revision ID: 0001
Revises:
Create Date: 2026-12-09
"""
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
    CREATE TABLE jobs (
        id                 uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        status             text NOT NULL DEFAULT 'queued' CHECK (status IN
                             ('queued', 'starting', 'running', 'succeeded', 'failed', 'cancelled', 'expired')),
        layout             smallint NOT NULL CHECK (layout BETWEEN 1 AND 5),
        team_size          smallint NOT NULL CHECK (team_size BETWEEN 2 AND 12),
        episodes           smallint NOT NULL CHECK (episodes >= 1),
        seed               bigint NOT NULL,
        policy_fingerprint text,
        created_at         timestamptz NOT NULL DEFAULT now(),
        claimed_at         timestamptz,           -- latest claim by a dispatcher
        started_at         timestamptz,           -- latest "started" event: the simulation began
        finished_at        timestamptz,
        heartbeat_at       timestamptz,           -- renewed by the owning dispatcher; the job's lease
        attempts           integer NOT NULL DEFAULT 0,
        worker_id          text,                  -- the dispatcher that owns the job
        cancel_requested   boolean NOT NULL DEFAULT false,
        error              text,
        result             jsonb,
        replay_path        text
    )""")
    op.execute("CREATE INDEX jobs_status_created_at ON jobs (status, created_at)")
    op.execute("""
    CREATE TABLE job_metrics (
        job_id                 uuid PRIMARY KEY REFERENCES jobs (id) ON DELETE CASCADE,
        attempts               integer NOT NULL,
        queue_wait_s           double precision,  -- created -> last claim
        start_delay_s          double precision,  -- last claim -> started event
        actor_cold             boolean,           -- true when a new actor had to be created for the job
        time_to_first_frame_s  double precision,  -- actor: run() called -> start message published
        duration_s             double precision,  -- actor: whole run
        steps                  integer,
        batch_steps_per_s      double precision,
        recorded_at            timestamptz NOT NULL DEFAULT now()
    )""")


def downgrade():
    op.execute("DROP TABLE job_metrics")
    op.execute("DROP TABLE jobs")
