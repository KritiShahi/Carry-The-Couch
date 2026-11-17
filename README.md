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

**Where things stand (Milestone 2):** v12 solves L1 (open floor) at 79.6% (training tolerances) and 50.0% (official). On L2 (wall) it reaches 63.1% and 20.1%. Trained with 2 agents, it still works with 3–12 agents. Next come making the couch too heavy for one agent, training with 2–4 agents, tighter precision, and levels L3–L5.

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
| `tests/` | Unit and integration tests |
| `artifacts/` | 900-episode test results (v10, v12), team-size test, and figures (`artifacts/figures/`) |
| `runs/` | Training logs (`metrics.csv`, `eval.csv`) for v10, v11 and v12 |
| `checkpoints/` | Trained policies for v10 and v12 (3 seeds each, `latest.pt`) |

## Main runs

| Run | Config | What it does |
|---|---|---|
| v10 | `configs/mappo_l1l2.json` | L1 (open floor), 2 agents |
| v12 | `configs/mappo_l2_from_v10.json` | Warm start from v10, trains L2 (wall) while practising L1 |

Train 3 seeds in parallel:

```bash
scripts/run_seeds_parallel.sh configs/mappo_l1l2.json 0 1 2          # v10
scripts/run_seeds_parallel.sh configs/mappo_l2_from_v10.json 0 1 2   # v12 (needs the v10 checkpoints)
```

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

## Results (v12, success rate, training / official tolerances)

| Method | L1 | L2 |
|---|---|---|
| Random | 0.8% / 0.3% | 0.0% / 0.0% |
| Heuristic (uses agent IDs) | 19.8% / 10.1% | 0.1% / 0.0% |
| Scripted, privileged global state | 76.6% / 49.6% | not run |
| **MAPPO v12** | **79.6% / 50.0%** | **63.1% / 20.1%** |

The scripted controller has no obstacle avoidance, so it isn't run on L2. The same v12 policy, trained with 2 agents, also works with 3–12 agents; see `artifacts/team_size_test_mappo_l1l2_v12.json`.

## Seeds

- Training: `seed*1000 + phase*50 + group`
- Validation: `10000 + 100*level + N`
- Test: 777–779 for the comparison above. Seeds 20000+ are reserved as a hidden test set.
