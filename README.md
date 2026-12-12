# Friction-aware MDP path planning for a quadruped (EECE 5550 final project)

A Unitree Go1 in MuJoCo walks across tile maps of normal ground, mud, ice and obstacles. Low
level, it trots with the convex model-predictive controller of the MIT Cheetah 3 paper
(Di Carlo et al., IROS 2018), which keeps every foot force inside the friction cone of the
tile under that foot. High level, we plan the route and speed with a **Markov decision process
solved by value iteration**, and compare it against **A\*** baselines on hand-made and randomly
generated maps, first in a grid model with slips and falls, then in full physics.

## Pipeline

```text
layout (text)  ──►  make_world.py / random_maps.py  ──►  MuJoCo world (per-tile friction)
      │
      ├──►  MDP_Planner   value iteration  ─┐
      └──►  AStar_Planner A* (+ replanning) ─┤ act(cell) -> (direction, speed)
                                             ▼
                        follow.py: lane-following velocity commands
                                             ▼
                        controller_mpc: convex MPC trot (friction pyramid uses the tile's mu)
```

**Maps.** One character per 1 m tile: `.` normal (mu 1.0), `m` mud (mu 0.4), `i` ice (mu 0.15),
`o` obstacle (1 m cube), `S` start, `G` goal. Hand-made maps live in `scripts/make_world.py`
(`path`, `icefield`, `gates`, `maze`, `split`). Random maps come from `scripts/random_maps.py`:
ice and mud blobs and short obstacle walls, start bottom-left, goal top-right, always solvable,
same seed, same map.

**MDP** (`Planner/MDP_Planner.py`). States are cells plus FALLEN; actions are 4 directions ×
3 speeds (0.2 / 0.4 / 0.6 m/s). On each terrain and speed the robot goes where it was told,
drifts sideways, or falls (e.g. ice at fast: 55% intended, 17% / 17% drift, 11% fall).
Reward per step is −(tile time) minus a terrain penalty (mud −2, ice −5); +100 at the goal,
−100 for a fall; γ = 0.99. Obstacles and the map edge block moves.

**A\*** (`Planner/AStar_Planner.py`). Same grid and the same step costs as the MDP reward, but
deterministic and at one fixed speed. Manhattan distance × (tile / speed) is the heuristic
(admissible, so paths are optimal). After a slip it replans from wherever the robot ended up.
Variants: *terrain (walk)*, *terrain (fast)*, and *shortest (walk)*, which ignores terrain.

**Path following** (`Planner/follow.py`). Every 10 ms: find the robot's cell, ask the planner for
(direction, speed) when the cell changes, walk toward the next cell centre with a lateral
correction onto the lane, heading held at 0. The MPC is told the friction under each planned
foothold. An episode ends at the goal, on a fall (trunk < 0.15 m or tilt > 60°), or on timeout.

## Results

### Grid model (35 maps: 5 hand-made + 30 random, 300 episodes each)

`python -m Planner.evaluate` → `results/grid/`. Slip ×1.0 is the MDP's own model; slip ×1.5
makes every drift and fall probability 50% higher than the MDP planned for.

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

![grid summary](results/grid/summary.png)
![policy and paths](results/grid/example_path.png)

### MuJoCo with the convex MPC

`python scripts/run_planner_sim.py --eval --random-maps 5 --seeds 3` → `results/sim/`.

| planner | runs | success | fell | timeout | time to goal (s) | time on ice (s) | foot slip (m) | off-plan cell moves | max tilt (deg) |
|---|---|---|---|---|---|---|---|---|---|
| MDP | 30 | 100% | 0% | 0% | 42.9 | 3.9 | 5.14 | 0.00 | 7.3 |
| A* terrain (walk) | 30 | 100% | 0% | 0% | 59.8 | 3.8 | 5.66 | 0.00 | 6.2 |
| A* terrain (fast) | 30 | 97% | 3% | 0% | 39.6 | 1.3 | 4.95 | 0.00 | 6.7 |
| A* shortest (walk) | 30 | 100% | 0% | 0% | 71.6 | 24.4 | 8.58 | 0.00 | 6.4 |

Per-run results are in `results/sim/summary.md` and `sim_runs.csv`.

![sim summary](results/sim/summary.png)
![trajectories on random_3](results/sim/traces_random_3.png)
![trajectories on icefield](results/sim/traces_icefield.png)

### Takeaways

- **Grid model:** the MDP reaches the goal most often under both slip levels. Nominally it
  scores 94% against 85% for the best A\*, and with 1.5× slip 90% against 75%. Map by map, its
  success rate is better than or equal to every A\* variant's on all 35 maps at nominal slip.
  With 1.5× slip, A\* terrain (walk) beats it on 3 maps.
  At nominal slip the MDP is being scored on its own model, so it is expected to win there.
  The 1.5× runs show the lead holds when the model underestimates the slipping.
- **The MDP wins by choosing its speed:** slow on ice, fast on safe ground. That makes it both
  safer than A\* (walk) and faster (49 s vs 58 s to the goal). Fixed-speed A\* has to trade
  one for the other: walking is slow everywhere, and going fast falls on ice.
- **MuJoCo:** the paper's friction-aware MPC is robust. Across 120 runs the only fall was
  A\* terrain (fast) on an ice strip (`random_3`, figure below). The MDP never fell. It took 43 s
  on average: 28% faster than A\* terrain (walk), and only 8% slower than the A\* that sprints
  everywhere. Shortest-path A\* spent 24 s per run on ice, slipped its feet 67% more, and was
  the slowest.
- **The grid model is more pessimistic than the physics.** In 120 MuJoCo runs the robot never
  slid into a cell it wasn't heading for. Fitting the MDP's slip and fall table to slip
  statistics measured in MuJoCo is the natural next step.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
unset PYTHONPATH        # a ROS install on PYTHONPATH can shadow the packages
pytest -q               # 124 tests, ~15 s
```

## Running things

```sh
# maps
python scripts/make_world.py                 # rebuild the hand-made worlds
python scripts/random_maps.py --n 5 --write   # print + write random_0..4 worlds

# planners on a map (prints, --plot shows a figure)
python -m Planner.MDP_Planner maze --plot
python -m Planner.AStar_Planner maze --plot

# watch a planner drive the robot (MuJoCo viewer)
python scripts/run_planner_sim.py --world split --planner mdp
python scripts/run_planner_sim.py --random 2 --planner astar-shortest
#   planners: mdp | astar | astar-fast | astar-shortest

# full comparisons (write results/)
python -m Planner.evaluate --maps 30 --episodes 300
python scripts/run_planner_sim.py --eval --random-maps 5 --seeds 3

# the controller alone
python scripts/launch_world.py --world models/go1/worlds/path.world.xml --command 0.5
```

## Repository structure

```text
controller_mpc/      convex MPC (mpc.py), trot controller (controller.py), Go1 loading, episode runner
Planner/
  MDP_Planner.py     MDP model, value iteration, policy extraction, MDPAgent
  AStar_Planner.py   A*, path helpers, AStarAgent (replans after slips)
  evaluate.py        grid Monte Carlo comparison, tables and figures
  follow.py          planner -> velocity commands -> MPC in MuJoCo
scripts/
  make_world.py      text layout -> MuJoCo world; hand-made maps
  random_maps.py     seeded random solvable maps
  run_planner_sim.py MuJoCo viewer runs and the headless comparison
  launch_world.py    run the controller at a fixed speed in a world
models/go1/          Go1 model, meshes, worlds/
research/            the MIT Cheetah 3 MPC paper and our notes
results/             grid/ and sim/ outputs (tables, CSVs, figures)
tests/               unit + integration tests
```

## References

- J. Di Carlo, P. M. Wensing, B. Katz, G. Bledt, S. Kim, "Dynamic Locomotion in the MIT Cheetah 3
  Through Convex Model-Predictive Control," IROS 2018.
  [link](https://dspace.mit.edu/entities/publication/bc8c7e1e-5830-443f-a879-787947111fcf)
- [Unitree Go1 model, MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go1)
