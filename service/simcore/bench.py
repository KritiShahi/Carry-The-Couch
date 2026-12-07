"""Speed test for the simulation core: physics + policy steps per second on one CPU thread (one Ray worker CPU).

For each layout and team size, at the largest batch a user may request (the episode cap), it runs a short warm-up,
then times STEPS steps of the full runner loop (policy, physics, focus-frame extraction). Results set the episode
caps and the playback delay (config.STEPS_PER_S; write-up in docs/simcore_benchmark.md).

    python -m service.simcore.bench            -> artifacts/simcore_benchmark.json, table printed
"""
import json
import platform
import time

import torch

from .config import LIMITS, PROJECT_ROOT
from .messages import JobRequest
from .policy import load_serving_policy
from .runner import SimulationRunner

LAYOUTS, SIZES = (1, 2, 3, 4, 5), (2, 4, 6, 8, 10, 12)
WARMUP, STEPS, REALTIME = 10, 100, 20.0  # 20 physics steps = 1 simulated second


def time_cell(policy, layout, n, b):
    cap = LIMITS.max_episodes(n)
    req = JobRequest.model_construct(layout=layout, team_size=n, episodes=b, seed=123)  # skips the cap check
    r = SimulationRunner(req, policy)
    it = r.run()
    t_start = time.perf_counter()
    next(it)                                                   # env build + reset
    setup = time.perf_counter() - t_start
    frames = 0
    t0 = None
    for msg in it:
        if msg["type"] != "frame":
            break
        frames += 1
        if frames == WARMUP:
            t0 = time.perf_counter()
        if frames == WARMUP + STEPS:
            break
    measured = frames - WARMUP
    sps = measured / (time.perf_counter() - t0)
    return {"layout": layout, "team_size": n, "batch": b, "within_cap": b <= cap, "setup_s": round(setup, 2),
            "steps_per_s": round(sps, 1), "realtime_x": round(sps / REALTIME, 2),
            "robot_steps_per_s": round(sps * b * n)}


def main():
    torch.set_num_threads(1)
    policy = load_serving_policy()
    rows = []
    for lv in LAYOUTS:
        for n in SIZES:
            row = time_cell(policy, lv, n, LIMITS.max_episodes(n))  # largest batch a user may request
            rows.append(row)
            print(row, flush=True)
    meta = {"machine": platform.platform(), "processor": platform.processor() or platform.machine(),
            "python": platform.python_version(), "torch": torch.__version__, "threads": 1,
            "date": time.strftime("%Y-%m-%d")}
    (PROJECT_ROOT / "artifacts").mkdir(exist_ok=True)
    (PROJECT_ROOT / "artifacts/simcore_benchmark.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    lines = ["| Layout | Robots | Episodes in batch | Steps/s | × real time | Env setup (s) |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| L{r['layout']} | {r['team_size']} | {r['batch']} | {r['steps_per_s']} | "
                     f"{r['realtime_x']} | {r['setup_s']} |")
    print("\n".join(lines))
    return rows, meta


if __name__ == "__main__":
    main()
