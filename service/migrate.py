"""Apply the database migrations (Alembic), safely from several processes at once.

    python -m service.migrate            # upgrade to the latest schema

The API and the dispatcher also call `upgrade()` on start-up. A PostgreSQL advisory lock makes concurrent callers
wait for each other, so each migration runs once.
"""
import logging
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, pool, text

from .settings import SERVICE

log = logging.getLogger(__name__)
MIGRATIONS = Path(__file__).resolve().parent / "migrations"
LOCK_ID = 7_316_001  # any constant; identifies this project's migration lock


def sqlalchemy_url(url: str) -> str:
    """postgresql://... -> postgresql+psycopg://... (SQLAlchemy should use psycopg 3, like the rest of the service)."""
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def upgrade(database_url: str = SERVICE.database_url, revision: str = "head") -> None:
    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS))
    cfg.set_main_option("sqlalchemy.url", sqlalchemy_url(database_url))
    engine = create_engine(sqlalchemy_url(database_url), poolclass=pool.NullPool)
    with engine.connect() as conn:
        conn.execute(text("SELECT pg_advisory_lock(:k)"), {"k": LOCK_ID})
        conn.commit()
        try:
            cfg.attributes["connection"] = conn
            command.upgrade(cfg, revision)
            conn.commit()
        finally:
            conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": LOCK_ID})
            conn.commit()
    engine.dispose()
    log.info("database schema at %s", revision)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    upgrade()
