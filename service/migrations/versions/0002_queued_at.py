"""jobs.queued_at: when the job last entered the queue

Queue expiry counts from here, so a job handed back or retried long after it was submitted gets its full waiting time
again instead of expiring at once.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-12
"""
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("ALTER TABLE jobs ADD COLUMN queued_at timestamptz")
    op.execute("UPDATE jobs SET queued_at = created_at")
    op.execute("ALTER TABLE jobs ALTER COLUMN queued_at SET DEFAULT now(), ALTER COLUMN queued_at SET NOT NULL")


def downgrade():
    op.execute("ALTER TABLE jobs DROP COLUMN queued_at")
