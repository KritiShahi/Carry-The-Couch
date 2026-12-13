"""Throwaway PostgreSQL and Valkey containers for the service tests (Testcontainers).

Tests that need them call `infra()` in setUpClass and are skipped when Docker is not running. The containers are
started once per test process and removed when it exits.
"""
import atexit
import os
import unittest

# Docker Desktop on macOS: Testcontainers' cleanup container (Ryuk) must mount the socket path inside the Docker VM,
# not the host's ~/.docker/run/docker.sock.
os.environ.setdefault("TESTCONTAINERS_DOCKER_SOCKET_OVERRIDE", "/var/run/docker.sock")
from typing import Optional, Tuple

_infra: Optional[Tuple[str, str]] = None
_error: Optional[str] = None


def docker_available() -> bool:
    try:
        import docker
        docker.from_env().ping()
        return True
    except Exception:
        return False


def infra() -> Tuple[str, str]:
    """(database_url, valkey_url) of fresh containers; raises SkipTest when Docker is not available."""
    global _infra, _error
    if _infra:
        return _infra
    if _error or not docker_available():
        _error = _error or "Docker is not running"
        raise unittest.SkipTest(_error)
    from testcontainers.core.container import DockerContainer
    from testcontainers.core.waiting_utils import wait_for_logs
    from testcontainers.postgres import PostgresContainer

    pg = PostgresContainer("postgres:17", username="sim", password="sim", dbname="sim", driver=None)
    pg.start()
    atexit.register(pg.stop)
    vk = DockerContainer("valkey/valkey:8").with_exposed_ports(6379)
    vk.start()
    atexit.register(vk.stop)
    wait_for_logs(vk, "Ready to accept connections", timeout=30)
    db_url = pg.get_connection_url()
    vk_url = f"redis://{vk.get_container_host_ip()}:{vk.get_exposed_port(6379)}/0"
    from service.migrate import upgrade
    upgrade(db_url)
    _infra = (db_url, vk_url)
    return _infra


def reset(db_url: str, vk_url: str) -> None:
    """Empty the tables and Valkey between tests."""
    import psycopg
    import valkey
    with psycopg.connect(db_url, autocommit=True) as conn:
        conn.execute("TRUNCATE jobs CASCADE")
    valkey.Valkey.from_url(vk_url).flushdb()
