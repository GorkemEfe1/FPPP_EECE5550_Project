# The three A* versions

Each folder has its own `astar.py`. All three search the same grid; only the step cost changes.

| Folder | Step cost | Speed |
|---|---|---|
| `normal/` | time to cross the tile (ignores terrain) | one fixed speed |
| `terrain_aware/` | time + mud/ice penalty | one fixed speed |
| `risk_aware/` | time + mud/ice penalty + 100 x chance of falling | picks the best speed for each terrain |

The report and slides compare the MDP with the **normal** version. `normal/astar.py` is a copy of
`path_planner/astar.py`, which is the one `evaluate.py` and `run_planner_sim.py` use.

## Run

From the repo root:

```sh
python -m astar_versions.normal.astar maze --plot
python -m astar_versions.terrain_aware.astar maze --plot
python -m astar_versions.risk_aware.astar maze --plot

python -m astar_versions.compare --maps 10 --episodes 200   # quick comparison with the MDP
python -m astar_versions.compare                            # full run, gives the table below
```

## Results

Grid simulation, 50 random maps, 1,000 runs per map. Time is the average over runs that reached the goal.

| Planner | Reached goal | Time (s) | Reward |
|---|---|---|---|
| MDP | 93.6% | 49.7 | 22.8 |
| Normal A*, slow | 87.6% | 121.0 | -76.5 |
| Normal A*, walk | 64.2% | 61.2 | -55.7 |
| Normal A*, fast | 41.6% | 42.1 | -76.5 |
| Terrain-aware A*, slow | 95.2% | 116.4 | -40.4 |
| Terrain-aware A*, walk | 83.6% | 58.7 | -3.8 |
| Terrain-aware A*, fast | 69.4% | 40.5 | -12.8 |
| Risk-aware A* | 93.2% | 50.2 | 21.2 |
