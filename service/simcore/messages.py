"""Job request model and the messages a job emits.

A job emits, in order:
  start   once: geometry (arena, walls, couch and robot sizes), each episode's goal, step limit, policy fingerprint,
          and playback_delay_s: how long the browser should buffer before playing at real time
  frame   every `frame_every` steps: the focus episode's poses, plus job progress
          {type, job_id, seq, t, focus, frame: [couch x, y, th, then x, y, th per robot], episodes_done, successes}
          every `status_every`-th frame also carries status: [{episode, state, dist}]
  result  once: success rate, 95% CI, timings and failure counts

One "focus" episode is streamed in full; the others report only their status. A viewer can move the focus to any
episode still running. When the focus episode ends, focus moves to the lowest-numbered episode still running, so the
viewer always sees robots moving.
"""
import math
from typing import List, Optional, Tuple

from pydantic import BaseModel, Field, model_validator

from .config import LIMITS


class JobRequest(BaseModel):
    """What a user submits. The seed is normally chosen by the server and recorded with the job."""

    layout: int = Field(ge=1, le=5)
    team_size: int = Field(ge=LIMITS.min_team, le=LIMITS.max_team)
    episodes: int = Field(ge=1)
    seed: Optional[int] = Field(default=None, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _episode_cap(self):
        cap = LIMITS.max_episodes(self.team_size)
        if self.episodes > cap:
            raise ValueError(f"episodes must be at most {cap} for a team of {self.team_size}")
        return self


def r3(values) -> List[float]:
    return [round(float(v), 3) for v in values]


def wilson_ci(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson score interval for a success rate."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 4), round(min(1.0, c + h), 4))
