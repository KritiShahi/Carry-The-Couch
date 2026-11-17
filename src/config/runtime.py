"""Runtime and CPU vectorization configuration for Carry the Couch Together."""
from dataclasses import dataclass, asdict
import json
import os
from pathlib import Path
from typing import Dict, Any


@dataclass
class RuntimeConfig:
    num_cpu_threads: int = 4
    num_interop_threads: int = 2
    num_train_envs: int = 128
    num_eval_envs: int = 50
    device: str = "cpu"
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RuntimeConfig":
        return cls(**data)

    @classmethod
    def from_file(cls, path: str) -> "RuntimeConfig":
        content = Path(path).read_text(encoding="utf-8")
        return cls.from_dict(json.loads(content))

    def apply_torch_cpu_settings(self) -> None:
        """Applies thread configuration to PyTorch CPU runtime if torch is available."""
        try:
            import torch
            torch.set_num_threads(self.num_cpu_threads)
            torch.set_num_interop_threads(self.num_interop_threads)
        except ImportError:
            pass  # Torch not yet loaded or running in standalone mode
