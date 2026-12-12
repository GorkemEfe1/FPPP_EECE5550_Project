# Grid evaluation

35 maps (path, icefield, gates, maze, split, random_0, ...), 300 episodes per map, planner and slip scale.

| slip scale | planner | success | fell | timeout | time to goal (s) | mean reward | ice tiles | replans | plan time (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 1.0 | MDP | 94.2% | 5.8% | 0.0% | 48.7 | 26.3 | 2.30 | 0.00 | 10.22 |
| 1.0 | A* terrain (walk) | 84.9% | 15.1% | 0.0% | 58.2 | 0.6 | 2.28 | 0.70 | 0.21 |
| 1.0 | A* terrain (fast) | 70.9% | 29.1% | 0.0% | 40.3 | -8.3 | 2.35 | 1.08 | 0.17 |
| 1.0 | A* shortest (walk) | 65.4% | 34.6% | 0.0% | 61.0 | -52.6 | 5.47 | 0.96 | 0.21 |
| 1.5 | MDP | 89.8% | 10.2% | 0.0% | 51.7 | 13.2 | 2.67 | 0.00 | 10.22 |
| 1.5 | A* terrain (walk) | 74.9% | 25.1% | 0.0% | 60.1 | -20.6 | 2.57 | 1.14 | 0.21 |
| 1.5 | A* terrain (fast) | 52.4% | 47.6% | 0.0% | 41.8 | -45.3 | 2.62 | 1.76 | 0.17 |
| 1.5 | A* shortest (walk) | 48.1% | 51.9% | 0.0% | 63.6 | -84.7 | 5.44 | 1.46 | 0.21 |

MDP success rate vs each baseline, map by map (better / tie / worse):

| slip scale | versus | better | tie | worse |
|---|---|---|---|---|
| 1.0 | A* shortest (walk) | 33 | 2 | 0 |
| 1.0 | A* terrain (fast) | 32 | 3 | 0 |
| 1.0 | A* terrain (walk) | 27 | 8 | 0 |
| 1.5 | A* shortest (walk) | 34 | 1 | 0 |
| 1.5 | A* terrain (fast) | 35 | 0 | 0 |
| 1.5 | A* terrain (walk) | 28 | 4 | 3 |
