# v16 vs baselines: team size N = 2–12, 20 kg couch

Official success (0.2 m / 8.6°; 500 steps, 1,000 on L2 and L5). 300 episodes per cell: test seeds 777–779 × 100. Solid walls, L3 corridor inset on. All controllers run with frozen behaviour; v16 was trained with N = 2 only.

## L1

| Controller | N=2 | N=3 | N=4 | N=5 | N=6 | N=8 | N=10 | N=12 |
|---|---|---|---|---|---|---|---|---|
| v16 (trained N=2) | 96% | 98% | 99% | 100% | 100% | 100% | 100% | 99% |
| Scripted planner | 51% | 47% | 45% | 44% | 48% | 48% | 52% | 50% |
| Heuristic (uses agent IDs) | 5% | 11% | 14% | 19% | 12% | 11% | 15% | 19% |
| Random | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |

## L2

| Controller | N=2 | N=3 | N=4 | N=5 | N=6 | N=8 | N=10 | N=12 |
|---|---|---|---|---|---|---|---|---|
| v16 (trained N=2) | 26% | 41% | 49% | 60% | 67% | 74% | 80% | 84% |
| Scripted planner + waypoints | 12% | 18% | 36% | 42% | 41% | 56% | 51% | 49% |
| Scripted planner | 1% | 9% | 8% | 11% | 12% | 16% | 16% | 20% |
| Heuristic (uses agent IDs) | 0% | 1% | 1% | 0% | 1% | 1% | 1% | 4% |
| Random | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |

## L3

| Controller | N=2 | N=3 | N=4 | N=5 | N=6 | N=8 | N=10 | N=12 |
|---|---|---|---|---|---|---|---|---|
| v16 (trained N=2) | 97% | 99% | 98% | 98% | 96% | 98% | 99% | 98% |
| Scripted planner | 28% | 70% | 67% | 76% | 81% | 84% | 83% | 89% |
| Heuristic (uses agent IDs) | 0% | 12% | 0% | 4% | 0% | 0% | 0% | 0% |
| Random | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |

## L4

| Controller | N=2 | N=3 | N=4 | N=5 | N=6 | N=8 | N=10 | N=12 |
|---|---|---|---|---|---|---|---|---|
| v16 (trained N=2) | 87% | 95% | 94% | 96% | 97% | 98% | 98% | 98% |
| Scripted planner + waypoints | 27% | 9% | 32% | 19% | 20% | 12% | 16% | 11% |
| Scripted planner | 0% | 7% | 13% | 26% | 32% | 49% | 55% | 55% |
| Heuristic (uses agent IDs) | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| Random | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |

## L5

| Controller | N=2 | N=3 | N=4 | N=5 | N=6 | N=8 | N=10 | N=12 |
|---|---|---|---|---|---|---|---|---|
| v16 (trained N=2) | 98% | 96% | 98% | 97% | 99% | 99% | 99% | 100% |
| Scripted planner + waypoints | 12% | 2% | 8% | 16% | 21% | 30% | 42% | 44% |
| Scripted planner | 0% | 27% | 19% | 28% | 32% | 50% | 58% | 55% |
| Heuristic (uses agent IDs) | 0% | 0% | 2% | 0% | 2% | 3% | 4% | 4% |
| Random | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
