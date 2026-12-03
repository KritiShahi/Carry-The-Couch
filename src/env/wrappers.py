"""Vectorized environment wrappers and factory functions for CouchTransport."""
from typing import Optional, Dict, Any, Union, Mapping
import torch
import vmas
from vmas.simulator.environment.environment import Environment

from src.body.design import BodyDesign
from src.env.couch_transport import CouchTransportScenario
from src.env.layouts import LayoutConfig, BaseLayout


# Longer episode limits for the layouts whose route around the obstacle is much longer than L1's (v16). Measured on
# 20,000 starts: the couch centre travels ~4.8 m on L2 (round the divider) and ~5.3 m on L5 (round the corner), vs ~1.8 m
# on L1; with solid walls the scripted planner needed ~620-960 steps for its successes there. Pass as
# max_steps_by_level=LONG_ROUTE_MAX_STEPS (or the same dict in a config's env_kwargs).
LONG_ROUTE_MAX_STEPS = {2: 1000, 5: 1000}


def resolve_max_steps(max_steps: int, level: Optional[int], max_steps_by_level: Optional[Mapping] = None) -> int:
    """Episode limit for a layout: max_steps, raised to max_steps_by_level[level] if that is larger (it never
    shortens an episode, so an 800-step training phase and a 500-step official test both become 1000 on L2/L5).
    Keys may be ints or strings (JSON configs)."""
    if not max_steps_by_level or level is None:
        return int(max_steps)
    limits = {int(k): int(v) for k, v in max_steps_by_level.items()}
    return max(int(max_steps), limits.get(int(level), 0))


def make_couch_env(
    num_envs: int = 128,
    n_agents: int = 2,
    device: Union[str, torch.device] = "cpu",
    seed: Optional[int] = 42,
    continuous_actions: bool = True,
    body_design: Optional[BodyDesign] = None,
    layout_config: Optional[LayoutConfig] = None,
    layout_level: Optional[int] = None,
    layout: Optional[BaseLayout] = None,
    noise_sigma: float = 0.05,
    max_steps: int = 500,
    max_steps_by_level: Optional[Mapping] = None,
    **scenario_kwargs: Any,
) -> Environment:
    """Instantiates a vectorized VMAS couch transport environment.
    
    Args:
        num_envs: Number of parallel environments (batch dimension).
        n_agents: Team size N in [2, 12].
        device: Computation device ('cpu' or torch.device).
        seed: Random seed for reproducibility.
        continuous_actions: Whether actions are continuous planar vectors.
        body_design: Optional creature morphology from BodyDesign.
        layout_config: Optional arena layout configuration.
        layout_level: Optional layout progression level (1 to 5).
        layout: Optional explicit BaseLayout instance.
        noise_sigma: Standard deviation for private stochastic noise channel.
        max_steps: Maximum horizon before truncation.
        max_steps_by_level: Optional {level: steps} raising the limit on given layouts (see resolve_max_steps).
        **scenario_kwargs: Additional parameters passed to CouchTransportScenario.
        
    Returns:
        Vectorized VMAS Environment instance.
    """
    level = layout_level if layout_level is not None else (
        layout.config.level if layout is not None else (layout_config.level if layout_config is not None else None))
    max_steps = resolve_max_steps(max_steps, level, max_steps_by_level)
    scenario = CouchTransportScenario(
        n_agents=n_agents,
        body_design=body_design,
        layout_config=layout_config,
        layout_level=layout_level,
        layout=layout,
        noise_sigma=noise_sigma,
        max_steps=max_steps,
        **scenario_kwargs,
    )

    env = vmas.make_env(
        scenario=scenario,
        num_envs=num_envs,
        device=device,
        continuous_actions=continuous_actions,
        max_steps=max_steps,
        seed=seed,
    )

    return env
