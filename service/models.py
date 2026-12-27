"""Pydantic models for the API contract (see service/contracts.md)."""
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from .simcore.messages import JobRequest

__all__ = ["JobRequest", "JobStatus", "TERMINAL", "ACTIVE", "JobOut", "JobList", "Progress", "FocusRequest", "EpisodeCap",
           "Config"]


class JobStatus(str, Enum):
    queued = "queued"          # waiting for a dispatcher
    starting = "starting"      # claimed; the actor is being placed, loading or building the environment
    running = "running"        # the actor reported "started": frames are flowing
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"
    expired = "expired"        # waited in the queue longer than SIM_QUEUE_EXPIRY_S


TERMINAL = frozenset({JobStatus.succeeded, JobStatus.failed, JobStatus.cancelled, JobStatus.expired})
ACTIVE = frozenset({JobStatus.starting, JobStatus.running})


class Progress(BaseModel):
    episodes_done: int
    successes: int
    t: float


class JobOut(BaseModel):
    # Answers always carry every field, so the page's generated types need not treat any as missing.
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    id: UUID
    status: JobStatus
    layout: int
    team_size: int
    episodes: int
    seed: int
    attempts: int
    cancel_requested: bool
    created_at: datetime
    claimed_at: Optional[datetime] = None
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    policy_fingerprint: Optional[str] = None
    error: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    replay_path: Optional[str] = None
    progress: Optional[Progress] = None
    queue_position: Optional[int] = None    # 1 = next; only while queued


class JobList(BaseModel):
    jobs: List[JobOut]


class FocusRequest(BaseModel):
    episode: int = Field(ge=0)              # counted from 0, as in the messages


class EpisodeCap(BaseModel):
    max_team_size: int                      # applies to teams up to this size (and above the previous cap's)
    max_episodes: int


class Config(BaseModel):
    """What a user may request, for the page's form."""
    layouts: List[int]
    min_team: int
    max_team: int
    episode_caps: List[EpisodeCap]
