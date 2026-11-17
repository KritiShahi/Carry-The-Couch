# Numbers behind the figures

## Figure 1: success on the same 900 test episodes

| Level | Method | Tolerance | Success | 95% CI | Seeds |
|---|---|---|---|---|---|
| L1 (open floor) | Random | train | 0.8% | 0.4%–1.6% | – |
| L1 (open floor) | Heuristic | train | 19.8% | 17.3%–22.5% | – |
| L1 (open floor) | MAPPO v10 | train | 73.2% | 70.2%–76.0% | 63% / 64% / 93% |
| L1 (open floor) | MAPPO v12 | train | 79.6% | 76.8%–82.1% | 68% / 75% / 96% |
| L1 (open floor) | Scripted | train | 76.6% | 73.7%–79.2% | – |
| L1 (open floor) | Random | official | 0.3% | 0.1%–1.0% | – |
| L1 (open floor) | Heuristic | official | 10.1% | 8.3%–12.3% | – |
| L1 (open floor) | MAPPO v10 | official | 39.7% | 36.5%–42.9% | 35% / 30% / 54% |
| L1 (open floor) | MAPPO v12 | official | 50.0% | 46.7%–53.3% | 41% / 38% / 72% |
| L1 (open floor) | Scripted | official | 49.6% | 46.3%–52.8% | – |
| L2 (dividing wall) | Random | train | 0.0% | 0.0%–0.4% | – |
| L2 (dividing wall) | Heuristic | train | 0.1% | 0.0%–0.6% | – |
| L2 (dividing wall) | MAPPO v10 | train | 18.6% | 16.2%–21.2% | 15% / 7% / 34% |
| L2 (dividing wall) | MAPPO v12 | train | 63.1% | 59.9%–66.2% | 43% / 59% / 87% |
| L2 (dividing wall) | Random | official | 0.0% | 0.0%–0.4% | – |
| L2 (dividing wall) | Heuristic | official | 0.0% | 0.0%–0.4% | – |
| L2 (dividing wall) | MAPPO v10 | official | 2.0% | 1.3%–3.1% | 2% / 1% / 3% |
| L2 (dividing wall) | MAPPO v12 | official | 20.1% | 17.6%–22.9% | 10% / 18% / 32% |

## Figure 3: success by starting angle error (degrees)

| Level | Tolerance | Method | 0–30 | 30–60 | 60–90 | 90–120 | 120–150 | 150–180 |
|---|---|---|---|---|---|---|---|---|
| L1 | train | Heuristic | 31% | 33% | 21% | 18% | 8% | 5% |
| L1 | train | Scripted | 98% | 91% | 82% | 67% | 63% | 55% |
| L1 | train | MAPPO v10 | 83% | 83% | 76% | 74% | 66% | 57% |
| L1 | train | MAPPO v12 | 83% | 84% | 82% | 77% | 73% | 77% |
| L1 | official | Heuristic | 18% | 20% | 12% | 7% | 1% | 1% |
| L1 | official | Scripted | 71% | 68% | 55% | 38% | 36% | 27% |
| L1 | official | MAPPO v10 | 54% | 45% | 41% | 38% | 26% | 31% |
| L1 | official | MAPPO v12 | 62% | 62% | 49% | 44% | 42% | 39% |
| L2 | train | Heuristic | 0% | 0% | 1% | 0% | 0% | 0% |
| L2 | train | MAPPO v10 | 33% | 22% | 15% | 15% | 17% | 7% |
| L2 | train | MAPPO v12 | 66% | 63% | 63% | 65% | 60% | 61% |
| L2 | official | Heuristic | 0% | 0% | 0% | 0% | 0% | 0% |
| L2 | official | MAPPO v10 | 3% | 4% | 1% | 1% | 1% | 1% |
| L2 | official | MAPPO v12 | 25% | 24% | 19% | 15% | 19% | 17% |

