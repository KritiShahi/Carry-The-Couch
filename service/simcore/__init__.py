"""Simulation core for the Carry the Couch simulation service (Phase 1, step 1).

Runs one simulation job (layout, team size, episodes, seed) as a single batched VMAS environment driven by the
trained v16 policy, and yields JSON-ready messages. It has no Ray, network or database code, so the API, the Ray
dispatcher and the tests can all use it unchanged.
"""
from .config import LIMITS, SimSettings
from .messages import JobRequest
from .policy import ServingPolicy, export_serving_checkpoint, load_serving_policy
from .runner import SimulationRunner

__all__ = ["LIMITS", "SimSettings", "JobRequest", "ServingPolicy", "export_serving_checkpoint",
           "load_serving_policy", "SimulationRunner"]
