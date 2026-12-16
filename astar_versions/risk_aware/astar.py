"""
Risk-aware A* for the Go1 friction maps.

Same grid search as the other two versions, but the cost of a step also includes the chance of
falling on that tile:

    cost = time to cross the tile + mud/ice penalty + 100 x P(fall | terrain, speed)

The penalties and fall probabilities are the ones the MDP uses (mdp.reward, mdp.uncertainty).
For each terrain A* takes the speed with the lowest cost, so it picks its own speed: fast on
normal ground, walk on mud, slow on ice. It still plans as if every step succeeds, and plans
again if the robot slips off the path.

Heuristic: Manhattan distance x the cheapest possible step (fast on normal ground), so it never
overestimates.

Run from the repo root:
    python -m astar_versions.risk_aware.astar
    python -m astar_versions.risk_aware.astar maze --plot
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import time
from dataclasses import dataclass
import numpy as np
import path_planner.mdp as mdp
import scripts.make_world as mw

Cell = tuple[int, int]
TERRAIN_NAMES = mdp.TERRAIN_NAMES
FALL_COST = 100  # same as the MDP's fall penalty


@dataclass
class AStarResult:
    path: list[Cell]  # start .. goal, inclusive; empty if the goal can't be reached
    cost: float  # total cost of the path
    expanded: int  # number of cells popped from the open list
    plan_time: float  # seconds spent searching

    @property
    def found(self) -> bool:
        return bool(self.path)


def risk_cost(t: int, s: str) -> float:
    """Cost of leaving a tile of terrain t at speed s, including the risk of falling."""
    return -mdp.reward(t, s) + FALL_COST * mdp.uncertainty[t][s]["fall"]


# the cheapest speed on each terrain
BEST_SPEED = {t: min(mdp.speed, key=lambda s: risk_cost(t, s)) for t in (mdp.norm, mdp.M, mdp.I)}


def step_cost(t: int) -> float:
    """Cost of leaving a tile of terrain t at its best speed."""
    return risk_cost(t, BEST_SPEED[t])


def heuristic(cell: Cell, goal: Cell) -> float:
    """Manhattan distance in tiles times the cheapest possible step."""
    return (abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])) * MIN_STEP


MIN_STEP = min(step_cost(t) for t in BEST_SPEED)


def neighbors(cell: Cell, terrain: np.ndarray):
    """Yield (direction, neighbor) for the 4-connected moves that stay on the map and
    don't run into an obstacle."""
    rows, cols = terrain.shape
    r, c = cell
    for d, (dr, dc) in mdp.direction.items():
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and terrain[nr, nc] != mdp.OBS:
            yield d, (nr, nc)


def astar(terrain: np.ndarray, start: Cell, goal: Cell,
          use_heuristic: bool = True) -> AStarResult:
    """Cheapest path from start to goal on the terrain grid.

    use_heuristic=False turns A* into Dijkstra (same path cost, more cells expanded)."""
    t0 = time.perf_counter()
    start, goal = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    h = (lambda cell: heuristic(cell, goal)) if use_heuristic else (lambda cell: 0.0)

    g = {start: 0.0}
    parent: dict[Cell, Cell] = {}
    tie = itertools.count()  # breaks ties in insertion order, so results are repeatable
    open_heap = [(h(start), next(tie), start)]
    closed: set[Cell] = set()
    expanded = 0

    while open_heap:
        _, _, cell = heapq.heappop(open_heap)
        if cell in closed:
            continue  # an older, worse copy of a cell we already expanded
        closed.add(cell)
        expanded += 1

        if cell == goal:
            path = [cell]
            while path[-1] != start:
                path.append(parent[path[-1]])
            path.reverse()
            return AStarResult(path, g[goal], expanded, time.perf_counter() - t0)

        cost = step_cost(int(terrain[cell]))
        for _, nxt in neighbors(cell, terrain):
            if nxt in closed:
                continue
            new_g = g[cell] + cost
            if new_g < g.get(nxt, np.inf):
                g[nxt] = new_g
                parent[nxt] = cell
                heapq.heappush(open_heap, (new_g + h(nxt), next(tie), nxt))

    return AStarResult([], np.inf, expanded, time.perf_counter() - t0)


def plan_layout(layout: list[str]) -> AStarResult:
    """Load a text layout (same format as make_world.WORLDS) and plan on it."""
    terrain, start, goal, _, _ = mdp.load_map(layout)
    return astar(terrain, start, goal)


def path_cost(path: list[Cell], terrain: np.ndarray) -> float:
    """Cost of walking an existing path at the given speed."""
    return float(sum(step_cost(int(terrain[cell])) for cell in path[:-1]))


def path_to_actions(path: list[Cell], terrain: np.ndarray) -> list[tuple[str, str]]:
    """The (direction, speed) actions that walk the path, in the MDP's action format."""
    moves = {v: k for k, v in mdp.direction.items()}
    return [(moves[(b[0] - a[0], b[1] - a[1])], BEST_SPEED[int(terrain[a])])
            for a, b in zip(path, path[1:])]


def path_to_waypoints(path: list[Cell], rows: int) -> list[tuple[float, float]]:
    """Tile centres in world metres (x, y), for a path follower in MuJoCo."""
    return [mdp.coord_grid(r, c, rows) for r, c in path]


def terrain_counts(path: list[Cell], terrain: np.ndarray) -> dict[str, int]:
    """How many tiles of each terrain the path stands on (goal tile excluded)."""
    counts = {name: 0 for name in TERRAIN_NAMES.values()}
    for cell in path[:-1]:
        counts[TERRAIN_NAMES[int(terrain[cell])]] += 1
    return counts


class AStarAgent:
    """Follows an A* path; if the robot ends up off the path (it slipped), plans again from
    where it is. act(cell) -> (direction, speed), the same interface as mdp.MDPAgent."""

    def __init__(self, terrain: np.ndarray, start: Cell, goal: Cell,
                 name: str = "A* (risk-aware)") -> None:
        self.terrain, self.goal = terrain, tuple(goal)
        self.name = name
        self.start = tuple(int(v) for v in start)
        self._cache: dict[Cell, AStarResult] = {}  # plans from each start cell (deterministic)
        first = self._plan(self.start)
        self.plan_time = first.plan_time  # time of the initial plan
        self.reset()

    def _plan(self, cell: Cell) -> AStarResult:
        if cell not in self._cache:
            self._cache[cell] = astar(self.terrain, cell, self.goal)
        return self._cache[cell]

    def reset(self) -> None:
        self.path = self._plan(self.start).path
        self.replans = 0

    def act(self, cell: Cell) -> tuple[str, str]:
        cell = (int(cell[0]), int(cell[1]))
        if cell not in self.path[:-1]:
            self.path = self._plan(cell).path  # slipped off the path: replan from here
            self.replans += 1
        i = self.path.index(cell)
        return path_to_actions(self.path[i:i + 2], self.terrain)[0]


def plot_paths(terrain: np.ndarray, start: Cell, goal: Cell, results: list[AStarResult],
               title: str = "A* paths"):
    """Draw the terrain grid with each result's path on top."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(mdp.TERRAIN_COLORS)
    fig, ax = plt.subplots(figsize=(1 + 0.6 * terrain.shape[1], 1 + 0.6 * terrain.shape[0]))
    ax.imshow(terrain, cmap=cmap, vmin=0, vmax=3)
    for res, color in zip(results, ["#e8a33d", "#d94f70", "#4fa3d9"]):
        if res.found:
            rs, cs = zip(*res.path)
            ax.plot(cs, rs, "-o", color=color, lw=2, ms=4,
                    label=f"risk-aware A*, cost {res.cost:.1f}")
    ax.plot(start[1], start[0], "s", color="#2f6fff", ms=12, label="start")
    ax.plot(goal[1], goal[0], "*", color="#2fd96b", ms=16, label="goal")
    ax.set_xticks(range(terrain.shape[1]))
    ax.set_yticks(range(terrain.shape[0]))
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=8)
    fig.tight_layout()
    return fig, ax


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("world", nargs="?", default="path", help="name in make_world.WORLDS")
    p.add_argument("--plot", action="store_true", help="show the paths on the map")
    p.add_argument("--save", help="save the plot to this file instead of showing it")
    args = p.parse_args(argv)

    if args.world not in mw.WORLDS:
        p.error(f"unknown world {args.world!r}. Available: {', '.join(mw.WORLDS)}")
    terrain, start, goal, rows, _ = mdp.load_map(mw.WORLDS[args.world])

    speeds = {TERRAIN_NAMES[t]: v for t, v in BEST_SPEED.items()}
    res = astar(terrain, start, goal)
    print(f"speed on each terrain: {speeds}")
    if res.found:
        print(f"{len(res.path) - 1} steps, cost {res.cost:.2f}, "
              f"{res.expanded} cells expanded in {res.plan_time * 1e3:.2f} ms")
        print(f"    tiles crossed: {terrain_counts(res.path, terrain)}")
        print(f"    path: {res.path}")
    else:
        print(f"no path from {start} to {goal}")

    if args.plot or args.save:
        import matplotlib.pyplot as plt

        plot_paths(terrain, start, goal, [res], title=f"A* on '{args.world}'")
        if args.save:
            plt.savefig(args.save, dpi=150, bbox_inches="tight")
            print(f"saved plot to {args.save}")
        else:
            plt.show()


if __name__ == "__main__":
    main()
