# MuJoCo evaluation

10 maps, 3 seed(s) per map and planner.

| planner | runs | success | fell | timeout | time to goal (s) | time on ice (s) | foot slip (m) | off-plan cell moves | max tilt (deg) |
|---|---|---|---|---|---|---|---|---|---|
| MDP | 30 | 100% | 0% | 0% | 42.9 | 3.9 | 5.14 | 0.00 | 7.3 |
| A* terrain (walk) | 30 | 100% | 0% | 0% | 59.8 | 3.8 | 5.66 | 0.00 | 6.2 |
| A* terrain (fast) | 30 | 97% | 3% | 0% | 39.6 | 1.3 | 4.95 | 0.00 | 6.7 |
| A* shortest (walk) | 30 | 100% | 0% | 0% | 71.6 | 24.4 | 8.58 | 0.00 | 6.4 |

Per run:

| map | planner | seed | outcome | time (s) | ice (s) | slip (m) |
|---|---|---|---|---|---|---|
| gates | MDP | 0 | goal | 38.7 | 0.0 | 5.36 |
| gates | MDP | 1 | goal | 38.8 | 0.0 | 5.38 |
| gates | MDP | 2 | goal | 38.7 | 0.0 | 5.36 |
| gates | A* terrain (walk) | 0 | goal | 56.7 | 0.0 | 5.03 |
| gates | A* terrain (walk) | 1 | goal | 56.2 | 0.0 | 5.01 |
| gates | A* terrain (walk) | 2 | goal | 56.5 | 0.0 | 5.00 |
| gates | A* terrain (fast) | 0 | goal | 38.8 | 0.0 | 4.51 |
| gates | A* terrain (fast) | 1 | goal | 38.5 | 0.0 | 4.50 |
| gates | A* terrain (fast) | 2 | goal | 38.6 | 0.0 | 4.52 |
| gates | A* shortest (walk) | 0 | goal | 61.5 | 8.8 | 6.68 |
| gates | A* shortest (walk) | 1 | goal | 62.0 | 9.8 | 6.73 |
| gates | A* shortest (walk) | 2 | goal | 61.6 | 9.2 | 6.79 |
| icefield | MDP | 0 | goal | 39.6 | 0.0 | 4.20 |
| icefield | MDP | 1 | goal | 39.8 | 0.0 | 4.33 |
| icefield | MDP | 2 | goal | 39.8 | 0.0 | 4.30 |
| icefield | A* terrain (walk) | 0 | goal | 57.4 | 0.0 | 5.27 |
| icefield | A* terrain (walk) | 1 | goal | 57.5 | 0.0 | 5.26 |
| icefield | A* terrain (walk) | 2 | goal | 57.5 | 0.0 | 5.24 |
| icefield | A* terrain (fast) | 0 | goal | 39.6 | 0.0 | 4.20 |
| icefield | A* terrain (fast) | 1 | goal | 39.8 | 0.0 | 4.33 |
| icefield | A* terrain (fast) | 2 | goal | 39.8 | 0.0 | 4.30 |
| icefield | A* shortest (walk) | 0 | goal | 116.1 | 103.6 | 15.46 |
| icefield | A* shortest (walk) | 1 | goal | 116.4 | 104.4 | 15.34 |
| icefield | A* shortest (walk) | 2 | goal | 116.1 | 103.9 | 15.60 |
| maze | MDP | 0 | goal | 46.0 | 8.8 | 6.09 |
| maze | MDP | 1 | goal | 45.7 | 8.8 | 5.98 |
| maze | MDP | 2 | goal | 46.0 | 8.9 | 6.10 |
| maze | A* terrain (walk) | 0 | goal | 58.1 | 5.3 | 6.38 |
| maze | A* terrain (walk) | 1 | goal | 57.6 | 5.2 | 6.35 |
| maze | A* terrain (walk) | 2 | goal | 57.8 | 5.3 | 6.41 |
| maze | A* terrain (fast) | 0 | goal | 40.3 | 3.8 | 5.38 |
| maze | A* terrain (fast) | 1 | goal | 39.9 | 3.7 | 5.31 |
| maze | A* terrain (fast) | 2 | goal | 40.6 | 4.3 | 5.71 |
| maze | A* shortest (walk) | 0 | goal | 58.1 | 5.3 | 6.38 |
| maze | A* shortest (walk) | 1 | goal | 57.6 | 5.2 | 6.35 |
| maze | A* shortest (walk) | 2 | goal | 57.8 | 5.3 | 6.41 |
| path | MDP | 0 | goal | 38.7 | 0.0 | 5.05 |
| path | MDP | 1 | goal | 38.8 | 0.0 | 5.11 |
| path | MDP | 2 | goal | 38.7 | 0.0 | 5.14 |
| path | A* terrain (walk) | 0 | goal | 57.0 | 0.0 | 4.85 |
| path | A* terrain (walk) | 1 | goal | 56.6 | 0.0 | 4.98 |
| path | A* terrain (walk) | 2 | goal | 56.7 | 0.0 | 4.85 |
| path | A* terrain (fast) | 0 | goal | 38.7 | 0.0 | 5.21 |
| path | A* terrain (fast) | 1 | goal | 38.3 | 0.0 | 5.20 |
| path | A* terrain (fast) | 2 | goal | 38.5 | 0.0 | 5.29 |
| path | A* shortest (walk) | 0 | goal | 93.6 | 46.4 | 11.92 |
| path | A* shortest (walk) | 1 | goal | 93.6 | 46.8 | 11.79 |
| path | A* shortest (walk) | 2 | goal | 93.6 | 46.7 | 11.83 |
| random_0 | MDP | 0 | goal | 40.5 | 0.0 | 5.14 |
| random_0 | MDP | 1 | goal | 40.7 | 0.0 | 5.20 |
| random_0 | MDP | 2 | goal | 40.5 | 0.0 | 5.20 |
| random_0 | A* terrain (walk) | 0 | goal | 52.5 | 0.0 | 4.83 |
| random_0 | A* terrain (walk) | 1 | goal | 51.9 | 0.0 | 4.92 |
| random_0 | A* terrain (walk) | 2 | goal | 52.2 | 0.0 | 4.90 |
| random_0 | A* terrain (fast) | 0 | goal | 37.0 | 0.0 | 5.39 |
| random_0 | A* terrain (fast) | 1 | goal | 36.6 | 0.0 | 5.46 |
| random_0 | A* terrain (fast) | 2 | goal | 36.7 | 0.0 | 5.54 |
| random_0 | A* shortest (walk) | 0 | goal | 70.6 | 35.5 | 10.80 |
| random_0 | A* shortest (walk) | 1 | goal | 70.0 | 35.5 | 10.74 |
| random_0 | A* shortest (walk) | 2 | goal | 70.3 | 35.5 | 10.78 |
| random_1 | MDP | 0 | goal | 40.1 | 0.0 | 4.12 |
| random_1 | MDP | 1 | goal | 39.7 | 0.0 | 4.15 |
| random_1 | MDP | 2 | goal | 39.8 | 0.0 | 4.18 |
| random_1 | A* terrain (walk) | 0 | goal | 59.2 | 0.0 | 5.01 |
| random_1 | A* terrain (walk) | 1 | goal | 58.6 | 0.0 | 4.98 |
| random_1 | A* terrain (walk) | 2 | goal | 58.9 | 0.0 | 5.03 |
| random_1 | A* terrain (fast) | 0 | goal | 40.0 | 0.0 | 4.40 |
| random_1 | A* terrain (fast) | 1 | goal | 39.7 | 0.0 | 4.40 |
| random_1 | A* terrain (fast) | 2 | goal | 40.0 | 0.0 | 4.49 |
| random_1 | A* shortest (walk) | 0 | goal | 63.0 | 0.0 | 6.02 |
| random_1 | A* shortest (walk) | 1 | goal | 62.6 | 0.0 | 5.99 |
| random_1 | A* shortest (walk) | 2 | goal | 62.7 | 0.0 | 5.97 |
| random_2 | MDP | 0 | goal | 57.7 | 23.9 | 7.70 |
| random_2 | MDP | 1 | goal | 57.7 | 23.9 | 7.83 |
| random_2 | MDP | 2 | goal | 57.7 | 23.9 | 7.74 |
| random_2 | A* terrain (walk) | 0 | goal | 54.8 | 7.7 | 5.65 |
| random_2 | A* terrain (walk) | 1 | goal | 54.4 | 7.7 | 5.63 |
| random_2 | A* terrain (walk) | 2 | goal | 54.5 | 7.7 | 5.62 |
| random_2 | A* terrain (fast) | 0 | goal | 39.0 | 6.0 | 6.13 |
| random_2 | A* terrain (fast) | 1 | goal | 38.2 | 5.5 | 5.86 |
| random_2 | A* terrain (fast) | 2 | goal | 38.5 | 5.6 | 5.94 |
| random_2 | A* shortest (walk) | 0 | goal | 63.0 | 13.4 | 8.33 |
| random_2 | A* shortest (walk) | 1 | goal | 62.5 | 13.4 | 8.18 |
| random_2 | A* shortest (walk) | 2 | goal | 62.7 | 13.4 | 8.18 |
| random_3 | MDP | 0 | goal | 47.3 | 6.6 | 5.71 |
| random_3 | MDP | 1 | goal | 47.4 | 6.6 | 5.67 |
| random_3 | MDP | 2 | goal | 47.6 | 6.9 | 5.69 |
| random_3 | A* terrain (walk) | 0 | goal | 83.3 | 26.0 | 8.39 |
| random_3 | A* terrain (walk) | 1 | goal | 82.9 | 25.3 | 8.32 |
| random_3 | A* terrain (walk) | 2 | goal | 82.6 | 25.1 | 8.26 |
| random_3 | A* terrain (fast) | 0 | goal | 41.8 | 3.1 | 5.88 |
| random_3 | A* terrain (fast) | 1 | fell | 39.6 | 3.3 | 5.67 |
| random_3 | A* terrain (fast) | 2 | goal | 42.0 | 3.2 | 5.96 |
| random_3 | A* shortest (walk) | 0 | goal | 65.7 | 30.3 | 9.27 |
| random_3 | A* shortest (walk) | 1 | goal | 65.4 | 30.5 | 9.20 |
| random_3 | A* shortest (walk) | 2 | goal | 65.1 | 30.0 | 9.28 |
| random_4 | MDP | 0 | goal | 39.5 | 0.0 | 4.04 |
| random_4 | MDP | 1 | goal | 39.3 | 0.0 | 3.92 |
| random_4 | MDP | 2 | goal | 39.4 | 0.0 | 4.06 |
| random_4 | A* terrain (walk) | 0 | goal | 58.7 | 0.0 | 5.65 |
| random_4 | A* terrain (walk) | 1 | goal | 58.2 | 0.0 | 5.58 |
| random_4 | A* terrain (walk) | 2 | goal | 58.4 | 0.0 | 5.53 |
| random_4 | A* terrain (fast) | 0 | goal | 40.0 | 0.0 | 4.35 |
| random_4 | A* terrain (fast) | 1 | goal | 39.7 | 0.0 | 4.24 |
| random_4 | A* terrain (fast) | 2 | goal | 39.9 | 0.0 | 4.34 |
| random_4 | A* shortest (walk) | 0 | goal | 63.1 | 0.0 | 5.59 |
| random_4 | A* shortest (walk) | 1 | goal | 62.6 | 0.0 | 5.51 |
| random_4 | A* shortest (walk) | 2 | goal | 62.8 | 0.0 | 5.47 |
| split | MDP | 0 | goal | 41.2 | 0.0 | 3.89 |
| split | MDP | 1 | goal | 40.9 | 0.0 | 3.87 |
| split | MDP | 2 | goal | 41.1 | 0.0 | 3.85 |
| split | A* terrain (walk) | 0 | goal | 63.1 | 0.0 | 5.70 |
| split | A* terrain (walk) | 1 | goal | 62.6 | 0.0 | 5.63 |
| split | A* terrain (walk) | 2 | goal | 62.8 | 0.0 | 5.59 |
| split | A* terrain (fast) | 0 | goal | 42.3 | 0.0 | 3.99 |
| split | A* terrain (fast) | 1 | goal | 42.0 | 0.0 | 3.94 |
| split | A* terrain (fast) | 2 | goal | 42.2 | 0.0 | 3.95 |
| split | A* shortest (walk) | 0 | goal | 63.1 | 0.0 | 5.70 |
| split | A* shortest (walk) | 1 | goal | 62.6 | 0.0 | 5.63 |
| split | A* shortest (walk) | 2 | goal | 62.8 | 0.0 | 5.59 |
