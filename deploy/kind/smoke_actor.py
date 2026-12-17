"""Phase 2 Step 1, check 3: start a SimulationActor on the cluster, as the dispatcher will.

Run inside the head pod (see docs/phase2_step1_howto.md):
    kubectl exec -i <head pod> -- python - < deploy/kind/smoke_actor.py
"""
import ray

ray.init(address="auto")   # this pod's cluster; KubeRay has set the token
print("cluster:", {k: v for k, v in ray.cluster_resources().items() if k in ("CPU", "memory")})

from service.dispatcher.actor import SimulationActor

# The head has no CPUs, so the actor (1 CPU) can only start on a worker. No job is run, so Valkey is never used.
actor = SimulationActor.remote("redis://unused:6379/0", "/data/replays", "/data/models/v16_s0_serving.pt", 60)
fingerprint = ray.get(actor.ready.remote(), timeout=180)
expected = "c13448dc5d1ef697f2036a657379c54e2240e775065adbe81e239502f10deb99"
print("actor loaded v16:", fingerprint[:16], "OK" if fingerprint == expected else "UNEXPECTED FINGERPRINT")
ray.kill(actor)
