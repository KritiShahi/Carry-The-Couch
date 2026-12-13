"""Simulation core for the Carry the Couch simulation service (Phase 1, step 1).

Runs one simulation job (layout, team size, episodes, seed) as a single batched VMAS environment driven by the
trained v16 policy, and yields JSON-ready messages. It has no Ray, network or database code, so the API, the Ray
dispatcher and the tests can all use it unchanged.
"""
from importlib import import_module

# Loaded on first use. The API needs only the request model and the limits, and its image has no torch.
_WHERE = {"LIMITS": ".config", "SimSettings": ".config", "JobRequest": ".messages", "ServingPolicy": ".policy",
          "export_serving_checkpoint": ".policy", "load_serving_policy": ".policy", "SimulationRunner": ".runner"}
__all__ = list(_WHERE)


def __getattr__(name: str):
    if name not in _WHERE:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_WHERE[name], __name__), name)
