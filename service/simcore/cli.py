"""Command line for the simulation core.

    # once: make the weights-only serving copy of v16 s0 (models/v16_s0_serving.pt)
    python -m service.simcore.cli export

    # run one job and print its messages as JSON lines (every 50th frame by default)
    python -m service.simcore.cli --layout 4 --team-size 8 --episodes 10 [--seed 1234] [--print-every 50]
"""
import argparse
import json
import logging
import sys

import torch

from .config import DEFAULT_MODEL_PATH, SOURCE_CHECKPOINT
from .messages import JobRequest
from .policy import export_serving_checkpoint, load_serving_policy
from .runner import SimulationRunner


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    if argv[:1] == ["export"]:
        ap = argparse.ArgumentParser(prog="simcore export")
        ap.add_argument("--src", default=str(SOURCE_CHECKPOINT))
        ap.add_argument("--dst", default=str(DEFAULT_MODEL_PATH))
        ap.add_argument("--expect", metavar="FINGERPRINT", help="fail if the policy is not this one")
        a = ap.parse_args(argv[1:])
        dst = export_serving_checkpoint(a.src, a.dst)
        fingerprint = load_serving_policy(dst).fingerprint
        print(f"wrote {dst} (fingerprint {fingerprint})")
        if a.expect and fingerprint != a.expect:
            print(f"wrong policy: expected fingerprint {a.expect}", file=sys.stderr)
            return 1
        return 0

    ap = argparse.ArgumentParser(prog="simcore")
    ap.add_argument("--layout", type=int, required=True)
    ap.add_argument("--team-size", type=int, required=True)
    ap.add_argument("--episodes", type=int, required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    ap.add_argument("--print-every", type=int, default=50, help="print every k-th frame message (0 = none)")
    a = ap.parse_args(argv)
    try:
        req = JobRequest(layout=a.layout, team_size=a.team_size, episodes=a.episodes, seed=a.seed)
    except ValueError as e:
        ap.error(str(e))
    torch.set_num_threads(1)  # one CPU per job, as on a Ray worker
    runner = SimulationRunner(req, load_serving_policy(a.model))
    for msg in runner.run():
        if msg["type"] == "frame":
            last = msg["episodes_done"] == req.episodes
            if not last and (not a.print_every or msg["seq"] % a.print_every):
                continue
            if "status" in msg:  # keep status lines short on the console
                msg = {**msg, "status": f"<{len(msg['status'])} episodes>"}
        elif msg["type"] == "start":
            msg = {**msg, "geometry": "<arena, walls, sizes>", "goals": f"<{len(msg['goals'])} goals>"}
        print(json.dumps(msg), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
