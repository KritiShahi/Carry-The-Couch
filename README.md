# Carry the Couch Together: Shared-Policy MAPPO

Identical agents with one shared policy learn to carry a couch to a goal pose in a 2D physics world (VMAS, PyTorch, CPU only). Each agent sees only its own local observations. The critic sees the global state during training and is not used at execution time.

## Team

| Name | Role |
|---|---|
| Kriti Shahi | MAPPO implementation, training and evaluation |

_Keep this table current: add or remove people, and update roles, whenever contributors change._

## Overview

Carry the Couch Together is a multi-agent reinforcement learning project. A team of identical box-shaped agents must work together to move a couch-shaped load to a goal position and orientation. The levels get harder step by step: open floor, then a wall, a passage, a gate the couch must be turned to fit through, an L-shaped corner, and finally odd-shaped loads.

Every agent runs the same neural network and sees only what is near it. No agent has a name, an index or an assigned role. Training uses MAPPO (multi-agent PPO). The critic sees the full state during training only; at run time each agent acts on its own local view.

## Problem statement

Moving a large object as a team means pushing, steering and holding still at the right moments, often in tight spaces. Most multi-robot systems handle this by giving each robot a fixed identity or role, or by using a central planner that knows everything. That doesn't scale well: adding robots means redesigning the roles or the planner.

This project asks: **can one shared policy, with no identities, no indices and no pre-assigned roles, learn physical coordination that keeps working as the team grows?** A second question is how the best body design for each agent, chosen under a fixed resource budget (mass, force, size, friction, sensing range), changes with team size.

## End goal and expected outcome

- **Scaling:** a policy trained with small teams (2–4 agents) works without retraining on large teams (8–12 agents), with at least 80% success at the official tolerances (0.2 m, 8.6°, 25 s).
- **The full layout ladder:** success on every level, from open floor up to the gate, the L-corner and odd-shaped loads.
- **Emergent roles:** evidence that identical agents take on different jobs by themselves: pushers that drive the couch forward, steerers that turn it, and anchors that act as a pivot.
- **Breaking ties:** evidence that small private random noise lets identical agents break symmetric deadlocks.
- **Body design:** evidence of how the best agent body under the budget shifts as teams get larger.
- **Baselines:** comparison against simple baselines and against a central planner with full information, which serves as the upper reference.

**Where things stand (v16, Milestone 3):** one policy trained with 2 agents on all five layouts (open floor, wall, corridor, gate, L-corner), with walls that now hold. At official tolerances with 2 agents it reaches L1 96%, L2 26%, L3 97%, L4 87% and L5 98%.
- **Team sizes:** the same weights, unchanged, carry a 20 kg couch with teams of 3–12 at 94–100% on L1 and L3–L5. On L2, success rises with team size to 84% at 12 agents.
- **Baselines:** v16 beats random actions, an ID-based heuristic, a scripted planner with full state, and the planner with hand-placed waypoints in every layout and team size.
- **Roles:** agents don't keep fixed roles. They act as interchangeable pushers that swap in and out about 8 times per 10 s.
- **Not done yet:** odd-shaped loads, the body-design search and the private-noise ablation.

**Milestone 4 (in progress): a simulation service.** Users pick a layout, team size and number of episodes, then watch the run live in 3D in the browser.
- **Phase 1 is done:** the whole service starts with one `docker compose up`. A FastAPI service puts jobs in a PostgreSQL queue, a dispatcher runs them on Ray actors, and Valkey and WebSockets carry the live frames to a React page. Leases, retries, time limits and cancellation are built in.
- **Phase 2 (in progress):** the same system on Kubernetes (kind + KubeRay) with autoscaling, monitoring, a load test and CI. See `docs/production_plan_simulation_quick.md`.
  - **Step 1 is done:** a local kind cluster (1 control-plane node, 2 workers) with the KubeRay operator. A test Ray cluster from the `couch-ray-sim` image passed all four checks: the worker joined with token authentication on, a simulation ran, a `SimulationActor` loaded v16, and the replay folder could be written.
  - **Step 2 is done:** the whole service runs on that cluster from one Helm chart (`make deploy`) at `http://localhost`. With five jobs submitted at once, Ray added a second worker pod, every job succeeded, and Ray removed the extra pod once idle.
  - **Step 3 is done:** Prometheus and Grafana monitor the service, and k6 loads it. With 1 to 20 users over 10 minutes on one laptop, all 345 jobs succeeded, 95% of them showed their first frame within 25 s (limit 60 s), and Ray scaled from 1 to 2 workers and back.
  - **Step 4 is done:** `make ci` runs the linters, all Python tests, the frontend tests and build, a browser test of the whole service, and the chart checks. GitHub runs the same checks on every pull request. After a merge it builds the images, scans them, and publishes them to AWS once that is set up (`docs/a3_part1_howto.md`).
- **Next:** stages I2 to I7 and test sessions on AWS, planned in `docs/plan_i2_i7_aws.md`. The page now lists the latest jobs and shows every episode as a tile; clicking a running one switches the live view to it.
- **Known limit:** a finished job shows only its result. Its 3D view cannot be played again.

**3D demo:** [interactive v16 replay](https://claude.ai/artifact/PYC69PffRjWjdZw2bjXEDp). Pick a layout and team size to watch a typical success or failure, with the results for every cell. The same page is in `artifacts/demo3d/` (`carry_the_couch_v16_demo.html` opens offline).

_Update this section, and the Overview and Problem statement if needed, whenever the project's direction changes._

## Setup

```bash
./setup_env.sh                  # creates .venv and installs requirements.txt
.venv/bin/python run_tests.py   # runs the test suite
```

## Layout

| Path | Contents |
|---|---|
| `src/env/` | Couch-transport environment and layouts (L1 open floor, L2 wall, ...) |
| `src/models/` | Shared actor-critic with a DeepSets teammate encoder |
| `src/training/` | MAPPO trainer, rollout collector, buffer, evaluation |
| `src/baselines/` | Heuristic and scripted (privileged) controllers |
| `src/body/`, `src/budget/` | Agent body design and budget validation |
| `configs/` | Training configs (see below) |
| `scripts/` | Evaluation, comparison, team-size test and plotting scripts |
| `scripts/baseline_matrix.py`, `scripts/eval_grid.py` | Every layout × team size for a policy and the baselines |
| `scripts/demo3d/` | 3D replay page: zero-shot cells, episode recording, page build |
| `scripts/role_analysis/` | Role labels and role persistence for v16 |
| `tests/` | Unit and integration tests |
| `artifacts/` | 900-episode test results (v10, v12), team-size test, and figures (`artifacts/figures/`) |
| `artifacts/zeroshot_v16/` | v16 and baselines on L1–L5 × 2–12 agents, 20 kg couch (`summary_with_baselines.json`, `baselines_comparison.md`) |
| `artifacts/role_v16/` | Role shares and role persistence per layout and team size |
| `artifacts/demo3d/` | 3D replay page (`web/` for hosting, `carry_the_couch_v16_demo.html` works offline) and recorded episodes |
| `runs/` | Training logs (`metrics.csv`, `eval.csv`) for v10, v11, v12, v13 and v16 |
| `service/simcore/` | Simulation core for the service: `SimulationRunner`, weights-only policy loading, request limits, message formats, command line and speed test |
| `service/api/` | FastAPI: submit, list, read and cancel jobs, live WebSocket stream, health; metrics on a private port |
| `service/replay_store.py` | Where finished replays are kept: a local folder or S3 |
| `deploy/aws/` | Terraform for AWS. `base/` stays between test sessions: data bucket, image registry, GitHub's access |
| `service/dispatcher/` | Dispatcher and Ray `SimulationActor`: claims jobs, runs them, handles leases, retries and time limits |
| `service/jobstore.py`, `service/migrations/` | The PostgreSQL job queue and its Alembic migrations |
| `service/contracts.md` | Job request, states, stream messages and Valkey keys |
| `frontend/` | Web page (React, TypeScript, Three.js): job form, status, live 3D view and result |
| `compose.yaml`, `compose.dev.yaml` | The whole service in containers; only PostgreSQL and Valkey, for development |
| `deploy/kind/` | Phase 2: the kind cluster (`cluster.yaml`, `create_cluster.sh`) and a test Ray cluster with its actor check (`smoke-raycluster.yaml`, `smoke_actor.py`), and the Traefik and monitoring settings |
| `deploy/helm/sim-platform/`, `Makefile` | Phase 2: the Helm chart for the whole service with its Grafana dashboards, and the commands to install, update and remove it |
| `loadtest/` | k6 smoke and load test |
| `scripts/ci.sh`, `ruff.toml` | The checks behind `make ci`, and its lint rules |
| `docs/` | Service plans (`production_plan_simulation_service.md` full, `production_plan_simulation_quick.md` quick start), the speed test write-up (`simcore_benchmark.md`) and run guides (`service_step2_howto.md`, `service_step4_howto.md`, `phase2_step1_howto.md`, `phase2_step2_howto.md`, `phase2_step3_howto.md`, `phase2_step4_howto.md`). `docs/proof/` has the terminal logs and screenshots of the manual runs |
| `checkpoints/` | Trained policies for v10, v12, v13 and v16 (3 seeds each, `latest.pt`); v13 is the starting point for v16 |

## Main runs

| Run | Config | What it does |
|---|---|---|
| v10 | `configs/mappo_l1l2.json` | L1 (open floor), 2 agents |
| v12 | `configs/mappo_l2_from_v10.json` | Warm start from v10, trains L2 (wall) while practising L1 |
| v13 | `configs/mappo_l1_v13.json` | L1 with steering to the goal angle, 2 agents |
| v16 | `configs/mappo_mix_v16.json` | Warm start from v13, adds L3, L4, L2 and L5 one at a time with solid walls; 2 agents |

Train 3 seeds in parallel:

```bash
scripts/run_seeds_parallel.sh configs/mappo_l1l2.json 0 1 2          # v10
scripts/run_seeds_parallel.sh configs/mappo_l2_from_v10.json 0 1 2   # v12 (needs the v10 checkpoints)
scripts/run_seeds_parallel.sh configs/mappo_l1_v13.json 0 1 2        # v13
scripts/run_seeds_parallel.sh configs/mappo_mix_v16.json 0 1 2       # v16 (needs the v13 checkpoints)
```

The v13 checkpoints are included (`checkpoints/mappo_l1_v13_s0` to `_s2`), so v16 can be retrained straight away. v13 itself trains from scratch.

## Evaluation

All methods are scored on the same 900 test episodes: test seeds 777–779, 300 episodes each, 2 agents. Two sets of tolerances are used:

- **Training tolerances:** 0.3 m / 0.3 rad (17°), 800 steps (40 s).
- **Official tolerances:** 0.2 m / 0.15 rad (8.6°), 500 steps (25 s).

```bash
.venv/bin/python scripts/compare_same_test.py --run mappo_l1l2_v12             # L1
.venv/bin/python scripts/compare_same_test.py --run mappo_l1l2_v12 --level 2   # L2
.venv/bin/python scripts/test_team_sizes.py --run mappo_l1l2_v12               # 3-12 agents
.venv/bin/python scripts/plot_results.py                                       # figures
```

### v16 across layouts and team sizes

Each cell uses 300 test episodes: test seeds 777–779, 100 episodes each, one v16 checkpoint per seed. The couch is 20 kg and walls are solid. L2 and L5 get 1,000 steps for their longer routes.

```bash
.venv/bin/python scripts/demo3d/eval_cell.py 4 8        # one cell: v16 on L4 with 8 agents
.venv/bin/python scripts/role_analysis/role_persistence.py 4   # roles on L4, all team sizes
```

## Results (v16, official success, 300 episodes per cell)

| Layout | N=2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|---|
| L1 open floor | 96% | 98% | 99% | 100% | 100% | 100% | 100% | 99% |
| L2 wall | 26% | 41% | 49% | 60% | 67% | 74% | 80% | 84% |
| L3 corridor | 97% | 99% | 98% | 98% | 96% | 98% | 99% | 98% |
| L4 gate | 87% | 95% | 94% | 96% | 97% | 98% | 98% | 98% |
| L5 L-corner | 98% | 96% | 98% | 97% | 99% | 99% | 99% | 100% |

Trained with 2 agents only; the larger teams use the same weights. Best baseline in each layout, over all team sizes: the scripted planner reaches 52% on L1, 89% on L3, 55% on L4 and 58% on L5; the planner with waypoints reaches 56% on L2. Random actions score 0% everywhere. Full table: `artifacts/zeroshot_v16/baselines_comparison.md`.

## Earlier results (v12, success rate, training / official tolerances)

| Method | L1 | L2 |
|---|---|---|
| Random | 0.8% / 0.3% | 0.0% / 0.0% |
| Heuristic (uses agent IDs) | 19.8% / 10.1% | 0.1% / 0.0% |
| Scripted, privileged global state | 76.6% / 49.6% | not run |
| **MAPPO v12** | **79.6% / 50.0%** | **63.1% / 20.1%** |

The scripted controller has no obstacle avoidance, so it isn't run on L2. The same v12 policy, trained with 2 agents, also works with 3–12 agents; see `artifacts/team_size_test_mappo_l1l2_v12.json`.

## Simulation service (Milestone 4)

### Run the whole service

Needs Docker. The images include the policy:

```bash
docker compose up --build -d                      # then open http://localhost:8080
docker compose down                               # stop; keeps the jobs and the replays
```

Details and settings: `docs/service_step4_howto.md`. To run the API and the dispatcher without containers: `docs/service_step2_howto.md`.

```bash
.venv/bin/pip install -r requirements-service.txt
.venv/bin/python -m pytest tests/test_service_*.py      # all but the executor tests need Docker, and are skipped without it
cd frontend && npm ci && npm test                       # playback tests
```

### Run on Kubernetes (Phase 2)

Needs Docker with 10 GB of memory, kind, Helm, kubectl and about 25 GB of free disk. Build the images and write the serving weights as above, stop Compose, then:

```bash
make cluster      # kind cluster (1 control-plane node, 2 workers), KubeRay and Traefik
make images       # load the three images onto the workers
make deploy       # install the service, then open http://localhost
make monitoring   # optional: Prometheus and Grafana, then `make deploy` again
make grafana      # dashboard at http://localhost:3000/d/carry-the-couch
make smoke        # k6: 1 user, 3 jobs; `make load` goes from 1 to 20 users. Needs k6
make destroy      # delete the cluster; keeps models/ and data/replays/
```

Every command, the checks and clean-up: `docs/phase2_step1_howto.md` (cluster and KubeRay), `docs/phase2_step2_howto.md` (the whole service) and `docs/phase2_step3_howto.md` (monitoring and load test).

### Check everything

```bash
.venv/bin/pip install -r requirements-service.txt
make ci           # lint, tests, frontend, browser test and chart. Needs Node 24, Helm and Docker running
make ci-images    # build the three images
```

Details: `docs/phase2_step4_howto.md`.

### Simulation core on its own

```bash
.venv/bin/python -m service.simcore.cli export                                      # one-time: write models/v16_s0_serving.pt
.venv/bin/python -m service.simcore.cli --layout 4 --team-size 8 --episodes 10      # run one job, print its messages
.venv/bin/python -m service.simcore.bench                                           # speed test -> artifacts/simcore_benchmark.json
.venv/bin/python -m pytest tests/test_simcore.py                                    # 13 tests
```

- **Weights-only copy:** the training checkpoint holds more than weights and can't be read with `torch.load(weights_only=True)`. `export` writes `models/v16_s0_serving.pt` (not committed; regenerate it with the command above; the Ray image makes its own copy when it is built), which the service loads with `weights_only=True` and rejects if the fingerprint doesn't match.
- **Limits:** layouts 1–5, teams of 2–12, at most 50 episodes per job for up to 6 agents and 20 above.
- **Speed (one CPU thread, Apple M4):** every layout runs at real time or faster with 12 agents; L5 with 12 agents is the closest. Details in `docs/simcore_benchmark.md`.

## Seeds

- Training: `seed*1000 + phase*50 + group`
- Validation: `10000 + 100*level + N`
- Test: 777–779 for the comparison above. Seeds 20000+ are reserved as a hidden test set.
