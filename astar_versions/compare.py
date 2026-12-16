"""Compare the MDP with all three A* versions in the grid simulation.

Run from the repo root:
    python -m astar_versions.compare                             # 50 maps x 1000 runs
    python -m astar_versions.compare --maps 10 --episodes 200    # quick look
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import path_planner.mdp as mdp
from astar_versions.normal import astar as normal
from astar_versions.risk_aware import astar as risk
from astar_versions.terrain_aware import astar as terrain_aware
from path_planner.evaluate import rollout
from scripts.random_maps import random_layout

# name: (random stream, how to make the planner)
PLANNERS = {
    "MDP": (0, lambda t, s, g: mdp.MDPAgent(t, s, g, name="MDP")),
    "Normal A*, slow": (8, lambda t, s, g: normal.AStarAgent(t, s, g, "slow")),
    "Normal A*, walk": (6, lambda t, s, g: normal.AStarAgent(t, s, g, "walk")),
    "Normal A*, fast": (7, lambda t, s, g: normal.AStarAgent(t, s, g, "fast")),
    "Terrain-aware A*, slow": (3, lambda t, s, g: terrain_aware.AStarAgent(t, s, g, "slow")),
    "Terrain-aware A*, walk": (4, lambda t, s, g: terrain_aware.AStarAgent(t, s, g, "walk")),
    "Terrain-aware A*, fast": (5, lambda t, s, g: terrain_aware.AStarAgent(t, s, g, "fast")),
    "Risk-aware A*": (99, lambda t, s, g: risk.AStarAgent(t, s, g)),
}


def run_map(job):
    """{planner: (runs that reached the goal, their total time, mean reward)} on one map."""
    seed, episodes = job
    t, s, g, _, _ = mdp.load_map(random_layout(seed))
    out = {}
    for name, (stream, make) in PLANNERS.items():
        agent, rng = make(t, s, g), np.random.default_rng([seed, stream, 100])
        runs = [rollout(agent, t, s, g, rng) for _ in range(episodes)]
        times = [r["time"] for r in runs if r["outcome"] == "goal"]
        out[name] = len(times), sum(times), float(np.mean([r["ret"] for r in runs]))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--maps", type=int, default=50)
    p.add_argument("--episodes", type=int, default=1000, help="runs per map and planner")
    a = p.parse_args(argv)
    with ProcessPoolExecutor() as ex:
        maps = list(ex.map(run_map, [(m, a.episodes) for m in range(a.maps)]))
    print(f"{'planner':<24}{'reached goal':>13}{'time (s)':>10}{'reward':>9}")
    for name in PLANNERS:
        goal, total, reward = (np.array(x) for x in zip(*(m[name] for m in maps)))
        time = total.sum() / goal.sum() if goal.sum() else float("nan")
        print(f"{name:<24}{100 * goal.sum() / (a.maps * a.episodes):>12.1f}%{time:>10.1f}{reward.mean():>9.1f}")


if __name__ == "__main__":
    main()
