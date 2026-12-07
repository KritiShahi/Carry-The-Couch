# Simulation core speed test

Phase 1, step 1 of [production_plan_simulation_quick.md](production_plan_simulation_quick.md). These numbers set the episode limits and the playback delay.

## Setup

- **Machine:** Apple M4 (10 cores, 16 GB), macOS 15.5, Python 3.12.7, torch 2.15.0.
- **One CPU thread** (`torch.set_num_threads(1)`), the same as one Ray worker CPU.
- **What is timed:** the full `SimulationRunner` loop: policy, physics and building each frame message. Each cell gets 10 warm-up steps, then 100 timed steps.
- **Batch size:** every cell runs at the largest batch a user may request: 50 episodes for N ≤ 6, 20 for N > 6.
- **Command:** `.venv/bin/python -m service.simcore.bench`. Raw results are in `artifacts/simcore_benchmark.json`.
- **Two runs:** the table below is the first run, and `STEPS_PER_S` in the config uses it because it is the slower one. `artifacts/simcore_benchmark.json` holds a rerun on 6 Dec, which was 5–20% faster in most cells; L5 with 12 robots reached 20.5 steps/s (1.03× real time). Timings vary by a few percent from run to run.

One physics step is 0.05 s, so **20 steps/s is real time**. The table shows steps per second, with the multiple of real time in brackets.

| Robots | L1 open | L2 wall | L3 corridor | L4 gate | L5 corner |
|---|---|---|---|---|---|
| 2 | 165 (8.3×) | 69 (3.5×) | 55 (2.8×) | 68 (3.4×) | 47 (2.3×) |
| 4 | 100 (5.0×) | 52 (2.6×) | 43 (2.1×) | 49 (2.4×) | 35 (1.8×) |
| 6 | 68 (3.4×) | 40 (2.0×) | 32 (1.6×) | 37 (1.8×) | 28 (1.4×) |
| 8 | 54 (2.7×) | 35 (1.8×) | 31 (1.5×) | 33 (1.7×) | 26 (1.3×) |
| 10 | 40 (2.0×) | 29 (1.4×) | 25 (1.3×) | 27 (1.4×) | 21 (1.1×) |
| 12 | 32 (1.6×) | 24 (1.2×) | 21 (1.1×) | 22 (1.1×) | 18 (0.9×) |

Environment setup takes under 0.05 s in every cell.

## Findings

- **Team size and walls set the speed. Batch size barely does.**
  - Going from 10 to 50 episodes in one batch costs only 3–20% speed: the cost is mostly per robot, not per episode.
  - Large batches are therefore cheap, so one job should run all its episodes in one batch, as `SimulationRunner` does.
  - Layouts with walls are 2–3.5× slower than the open floor, because of the solid-wall correction after each step.
- **Every cell runs at or above real time except L5 with 12 robots (0.9×).**
  - At 50 episodes, 12 robots dropped to 0.8× on L5 and about 0.95× on L3 and L4. That is why teams above 6 are capped at 20 episodes.
- **One job uses one CPU.** On this 10-core laptop, about 8 jobs can run at full speed at once. The rest wait in the queue. Phase 2 and the load tests measure this properly.

## Settings chosen

These are in `service/simcore/config.py`.

| Setting | Value | Reason |
|---|---|---|
| Episode limit | 50 for N ≤ 6, 20 for N = 7–12 | Keeps nearly every cell above real time |
| Frames streamed | every step (20 per simulated second) | Smooth playback; about 0.5 KB of JSON per frame at N = 12, so about 10 KB/s per viewer |
| Playback delay | `playback_delay_s(layout, N, max_steps)`, sent in the `start` message | See below |

**How the playback delay works:**
- **Base:** a 2 s margin.
- **Slow cells:** on top of that, the time the whole run would fall behind real time, assuming the worker runs 10% slower than measured (containers, shared CPUs).
- **Speed estimate:** for team sizes between the measured ones (3, 5, 7, 9, 11), the speed is interpolated between neighbours.
- **Result:** 2 s in almost every cell. It rises to 3–4 s for L3/L4 at N = 12 and for L5 at N = 10, 9 s at N = 11, and 14 s at N = 12. L2 and L5 run 1,000 steps (50 s simulated), so a small speed shortfall adds up.

**Re-measure** in the containers on kind (Phase 2) and update `STEPS_PER_S` in the config. A container CPU may be slower than this laptop.
