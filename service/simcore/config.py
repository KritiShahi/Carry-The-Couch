"""Fixed simulation settings and request limits for the simulation service.

The environment settings match the official v16 evaluation (and the 3D demo): 20 kg couch, solid walls, L3 corridor
inset, official tolerances 0.2 m / 0.15 rad, 500 steps (1,000 on L2 / L5), private noise sigma 0.05.
"""
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:  # the simulation code lives in the project's src/ package
    sys.path.insert(0, str(PROJECT_ROOT))

# Where the serving copy of the v16 weights lives. In containers this is the mounted /data directory.
DEFAULT_MODEL_PATH = Path(os.environ.get("SIM_MODEL_PATH", PROJECT_ROOT / "models" / "v16_s0_serving.pt"))
# The training checkpoint the serving copy is exported from (trusted, produced by this project).
SOURCE_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "mappo_mix_v16_s0" / "latest.pt"


@dataclass(frozen=True)
class SimSettings:
    """Environment settings used for every job (users choose only layout, team size and episodes)."""

    couch_mass: float = 20.0
    pos_tol: float = 0.2            # m
    rot_tol: float = 0.15           # rad
    base_max_steps: int = 500       # L2 / L5 get LONG_ROUTE_MAX_STEPS (1,000) via resolve_max_steps
    noise_sigma: float = 0.05
    dt: float = 0.05                # simulated seconds per physics step
    env_kwargs: Dict = field(default_factory=lambda: dict(
        shape_aware_spawn=True, safe_spawn=True, fix_goal_distance=True, corridor_inset=True, solid_walls=True))


@dataclass(frozen=True)
class Limits:
    """What a user may request. Episode caps come from the speed test (docs/simcore_benchmark.md)."""

    layouts: tuple = (1, 2, 3, 4, 5)
    min_team: int = 2
    max_team: int = 12             # src/body/factory.py caps teams at 12
    # Largest team size (inclusive) -> maximum episodes per job.
    episode_caps: tuple = ((6, 50), (12, 20))  # keeps every cell near or above real time
    frame_every: int = 1            # stream every physics step: 20 frames per simulated second
    status_every: int = 10          # include per-episode status on every 10th frame message

    def max_episodes(self, team_size: int) -> int:
        for upto, cap in self.episode_caps:
            if team_size <= upto:
                return cap
        raise ValueError(f"team size {team_size} above {self.max_team}")


LIMITS = Limits()
SETTINGS = SimSettings()


# Speed test (python -m service.simcore.bench, 1 CPU thread, Apple Silicon laptop, 2026-12-06): physics + policy steps
# per second at the episode cap (50 episodes for N <= 6, 20 above). 20 steps = 1 simulated second.
# Values from the first run; the rerun in artifacts/simcore_benchmark.json is faster. The slower run is kept on purpose.
STEPS_PER_S = {
    1: {2: 165.2, 4: 100.2, 6: 68.0, 8: 54.1, 10: 39.9, 12: 31.7},
    2: {2: 69.4, 4: 52.0, 6: 40.0, 8: 35.3, 10: 28.6, 12: 23.7},
    3: {2: 55.2, 4: 42.6, 6: 32.1, 8: 30.6, 10: 25.4, 12: 21.1},
    4: {2: 68.2, 4: 48.5, 6: 36.5, 8: 33.4, 10: 27.1, 12: 22.1},
    5: {2: 46.9, 4: 35.3, 6: 27.8, 8: 26.1, 10: 21.4, 12: 18.1},
}
PLAYBACK_MARGIN_S = 2.0   # always buffer this much, for jitter and network
SPEED_SAFETY = 0.9        # assume the worker runs 10% slower than measured (containers, shared CPUs)


def expected_steps_per_s(layout: int, team_size: int) -> float:
    """Measured speed, interpolated linearly for team sizes between the measured ones."""
    table = STEPS_PER_S[layout]
    sizes = sorted(table)
    if team_size in table:
        return table[team_size]
    lo = max(n for n in sizes if n < team_size)
    hi = min(n for n in sizes if n > team_size)
    w = (team_size - lo) / (hi - lo)
    return table[lo] + w * (table[hi] - table[lo])


def playback_delay_s(layout: int, team_size: int, max_steps: int, realtime: float = 20.0) -> int:
    """Seconds the browser should buffer before playing at real time so playback never catches up with the
    simulation: margin + how far the whole run would fall behind real time, at the cautious speed estimate."""
    sps = SPEED_SAFETY * expected_steps_per_s(layout, team_size)
    behind = max(0.0, max_steps * (1.0 / sps - 1.0 / realtime))
    return int(math.ceil(PLAYBACK_MARGIN_S + behind))
