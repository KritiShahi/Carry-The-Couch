"""Vectorized environment wrappers and factory functions for CouchTransport."""
from typing import Optional, Dict, Any, Union
import torch
import vmas
from vmas.simulator.environment.environment import Environment

from src.body.design import BodyDesign
from src.env.couch_transport import CouchTransportScenario
from src.env.layouts import LayoutConfig, BaseLayout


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
        **scenario_kwargs: Additional parameters passed to CouchTransportScenario.
        
    Returns:
        Vectorized VMAS Environment instance.
    """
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
