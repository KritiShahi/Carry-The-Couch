"""SimulationActor: a Ray actor holding one CPU, the v16 policy and a Valkey connection.

Actors are kept warm by the dispatcher and reused for many jobs, so the process start, the torch and VMAS imports
and the policy load are paid once per actor, not once per job. Each job still builds its own environment.
"""
import logging

import ray


@ray.remote(num_cpus=1, max_restarts=0)
class SimulationActor:
    def __init__(self, valkey_url: str, replay_dir: str, model_path: str, key_ttl_s: int,
                 replay_store: str = ""):
        import torch
        import valkey

        from ..replay_store import open_store
        from ..simcore.policy import load_serving_policy
        from .executor import JobExecutor

        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
        torch.set_num_threads(1)   # one CPU per actor, as in the speed test
        self.executor = JobExecutor(valkey.Valkey.from_url(valkey_url), load_serving_policy(model_path),
                                    replay_dir, key_ttl_s, open_store(replay_store, replay_dir))

    def ready(self) -> str:
        """Returns the policy fingerprint once the actor has loaded."""
        return self.executor.policy.fingerprint

    def run(self, job: dict) -> dict:
        return self.executor.run(job)
