"""Settings shared by the API and the dispatcher, read from environment variables.

Every value has a default that works with compose.dev.yaml on a laptop. In containers and on Kubernetes the same
variables are set by Compose or Helm.
"""
import os
from dataclasses import dataclass
from pathlib import Path

from .simcore.config import PROJECT_ROOT


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass(frozen=True)
class ServiceSettings:
    database_url: str = os.environ.get("DATABASE_URL", "postgresql://sim:sim@localhost:5432/sim")
    valkey_url: str = os.environ.get("VALKEY_URL", "redis://localhost:6379/0")
    # Empty: the dispatcher starts a local Ray instance. "auto" or "ray://host:10001": join an existing cluster.
    ray_address: str = os.environ.get("RAY_ADDRESS", "")
    data_dir: Path = Path(os.environ.get("SIM_DATA_DIR", PROJECT_ROOT / "data"))
    # Empty: replays stay in data_dir/replays. "s3://bucket/folder": finished replays go to S3.
    replay_store: str = os.environ.get("SIM_REPLAY_STORE", "")

    # Queue and job limits
    max_queue: int = _int("SIM_MAX_QUEUE", 100)                  # queued jobs; POST /jobs answers 429 beyond this
    queue_expiry_s: float = _float("SIM_QUEUE_EXPIRY_S", 600)    # queued longer than this -> expired
    start_timeout_s: float = _float("SIM_START_TIMEOUT_S", 120)  # starting longer than this -> failed
    job_time_limit_s: float = _float("SIM_JOB_TIME_LIMIT_S", 600)  # running longer than this -> failed
    max_attempts: int = _int("SIM_MAX_ATTEMPTS", 3)              # first try + 2 retries after a crash

    # Leases: the dispatcher renews heartbeat_at for its jobs; a job whose heartbeat is older than lease_s is
    # taken back (its dispatcher is gone) and retried or failed.
    heartbeat_s: float = _float("SIM_HEARTBEAT_S", 10)
    lease_s: float = _float("SIM_LEASE_S", 60)

    # Dispatcher
    max_concurrent: int = _int("SIM_MAX_CONCURRENT", 0)   # 0: the number of CPUs in the Ray cluster
    warm_pool: int = _int("SIM_WARM_POOL", 2)             # idle actors kept loaded, ready for the next job
    poll_s: float = _float("SIM_POLL_S", 0.5)             # how often the dispatcher looks for new jobs when idle
    event_grace_s: float = _float("SIM_EVENT_GRACE_S", 2.0)  # wait this long for a late "started" event
    dispatcher_metrics_port: int = _int("SIM_DISPATCHER_METRICS_PORT", 9101)

    # The API's metrics have a port of their own, so whatever publishes the API never publishes them. 0: no metrics.
    api_metrics_port: int = _int("SIM_API_METRICS_PORT", 9102)
    api_metrics_refresh_s: float = _float("SIM_API_METRICS_REFRESH_S", 5.0)   # how often jobs are counted for them

    # Valkey keys live this long after a job ends, for late viewers; PostgreSQL keeps the result for good.
    key_ttl_s: int = _int("SIM_KEY_TTL_S", 3600)

    @property
    def replay_dir(self) -> Path:
        return self.data_dir / "replays"

    @property
    def model_path(self) -> Path:
        from .simcore.config import DEFAULT_MODEL_PATH
        return DEFAULT_MODEL_PATH


SERVICE = ServiceSettings()


# ------------------------------------------------------------------ Valkey names
EVENTS_CHANNEL = "jobs:events"   # actor -> dispatcher: {"event": "started", "job_id", "attempt"}


def channel(job_id) -> str:
    """Pub/Sub channel carrying a job's start, frame, result and end messages."""
    return f"job:{job_id}"


def start_key(job_id) -> str:
    return f"job:{job_id}:start"


def result_key(job_id) -> str:
    """The job's terminal message: the actor's result, or the dispatcher's end message."""
    return f"job:{job_id}:result"


def progress_key(job_id) -> str:
    return f"job:{job_id}:progress"


def cancel_key(job_id) -> str:
    return f"job:{job_id}:cancel"


def focus_key(job_id) -> str:
    """The episode a viewer asked to watch."""
    return f"job:{job_id}:focus"
