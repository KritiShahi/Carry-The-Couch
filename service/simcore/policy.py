"""Safe loading of the v16 policy for serving.

Training checkpoints hold more than weights (optimizer, RNG states, numpy arrays, config), so they can only be read
with torch.load(weights_only=False), which can run code from a tampered file. The service therefore never reads
them. Instead, `export_serving_checkpoint` makes a one-time serving copy from our own trusted checkpoint that holds
only tensors and plain Python values, and the service loads that copy with weights_only=True.

The policy fingerprint (SHA-256 over the actor and its input normalisers, stored at training time) is checked on
every load, so altered weights are rejected.
"""
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, Union

import torch

from .config import DEFAULT_MODEL_PATH, SOURCE_CHECKPOINT

log = logging.getLogger(__name__)
SERVING_FORMAT = 1


@dataclass
class ServingPolicy:
    policy: torch.nn.Module
    fingerprint: str              # policy_sha256
    act: Callable                 # act(obs, env) -> list of [B, 2] actions, deterministic
    env_kwargs: Dict              # env settings the policy needs (v16 lidar sensing)
    path: str


def export_serving_checkpoint(src: Union[str, Path] = SOURCE_CHECKPOINT,
                              dst: Union[str, Path] = DEFAULT_MODEL_PATH) -> Path:
    """Write a weights-only serving copy of a trusted training checkpoint. Run once, offline."""
    from src.training.train import load_policy  # trusted read; also verifies the stored fingerprint

    src, dst = Path(src), Path(dst)
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    policy = load_policy(str(src))
    serving = {
        "format": SERVING_FORMAT,
        "model": {k: v.detach().clone() for k, v in policy.state_dict().items()},
        "model_config": _plain(ckpt["model_config"]),
        "policy_sha256": str(ckpt["policy_sha256"]),
        "source": {"run_name": str(ckpt.get("config", {}).get("run_name", "")),
                   "global_iter": int(ckpt.get("train_state", {}).get("global_iter", -1))},
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(serving, dst)
    load_serving_policy.cache_clear()
    _read(dst)  # prove the copy loads with weights_only=True and matches its fingerprint
    return dst


def _plain(x):
    """Convert to plain Python types so weights_only=True can read it."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (bool, int, float, str)) or x is None:
        return x
    if hasattr(x, "item"):
        return x.item()
    raise TypeError(f"cannot store {type(x).__name__} in a serving checkpoint")


def _read(path: Path) -> ServingPolicy:
    from src.models.shared_policy import SharedActorCritic
    from src.training.evaluate import policy_act_fn

    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != SERVING_FORMAT:
        raise ValueError(f"{path} is not a serving checkpoint (format {data.get('format')!r})")
    policy = SharedActorCritic(**data["model_config"])
    policy.load_state_dict(data["model"])
    policy.eval()
    fp = policy.actor_parameters_sha256()
    if fp != data["policy_sha256"]:
        raise ValueError(f"policy fingerprint mismatch in {path}: weights were altered")
    act = policy_act_fn(policy, deterministic=True)
    return ServingPolicy(policy=policy, fingerprint=fp, act=act, env_kwargs=dict(act.env_kwargs), path=str(path))


@lru_cache(maxsize=4)
def load_serving_policy(path: Union[str, Path] = DEFAULT_MODEL_PATH) -> ServingPolicy:
    """Load the serving policy once per process (cached) and log its fingerprint."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; create it once with "
                                f"`python -m service.simcore.cli export`")
    sp = _read(path)
    log.info("loaded policy %s (fingerprint %s)", path, sp.fingerprint)
    return sp
