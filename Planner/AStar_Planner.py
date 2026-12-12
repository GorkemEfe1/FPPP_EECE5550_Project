"""
A* baseline planner for the Go1 friction maps.

Loads maps the same way as the MDP planner (Planner/MDP_Planner.py) and plans on the same
4-connected grid, so the two can be compared tile for tile. Obstacle tiles ("o") are blocked.

Two cost modes:
  terrain   cost of a step = -mdp.reward(terrain, speed): time to cross the tile plus the
            mud/ice penalty, the same numbers the MDP uses. A* knows what each terrain costs
            but assumes every step succeeds (no slipping, no falling).
  shortest  cost of a step = time to cross the tile; terrain is ignored.

A* moves at one fixed speed for the whole path (default "walk"). When the robot slips off the
planned path, AStarAgent plans again from wherever it ended up.

Heuristic: Manhattan distance x (TILE / speed). Every step costs at least that much, so the
heuristic never overestimates and the path found is the cheapest one.

Run from the repo root:
    python -m Planner.AStar_Planner                      # plan on the "path" world
    python -m Planner.AStar_Planner path --mode both --plot
    python -m Planner.AStar_Planner --speed fast
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import time
from dataclasses import dataclass

import numpy as np

import Planner.MDP_Planner as mdp
import scripts.make_world as mw

Cell = tuple[int, int]
MODES = ("terrain", "shortest")
TERRAIN_NAMES = mdp.TERRAIN_NAMES


@dataclass
class AStarResult:
    path: list[Cell]  # start .. goal, inclusive; empty if the goal can't be reached
    cost: float  # total cost of the path under the chosen mode
    expanded: int  # number of cells popped from the open list
    plan_time: float  # seconds spent searching
    speed: str
    mode: str

    @property
    def found(self) -> bool:
        return bool(self.path)


def step_cost(t: int, s: str, mode: str = "terrain") -> float:
    """Cost of leaving a tile of terrain t at speed s.

    Like the MDP's reward, a step is charged by the tile the robot is leaving."""
    if mode == "terrain":
        return -mdp.reward(t, s)
    if mode == "shortest":
        return mw.TILE / mdp.speed[s]
    raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")


def heuristic(cell: Cell, goal: Cell, s: str) -> float:
    """Manhattan distance in tiles times the cheapest possible step (normal ground)."""
    return (abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])) * mw.TILE / mdp.speed[s]


def neighbors(cell: Cell, terrain: np.ndarray):
    """Yield (direction, neighbor) for the 4-connected moves that stay on the map and
    don't run into an obstacle."""
    rows, cols = terrain.shape
    r, c = cell
    for d, (dr, dc) in mdp.direction.items():
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and terrain[nr, nc] != mdp.OBS:
            yield d, (nr, nc)


def astar(terrain: np.ndarray, start: Cell, goal: Cell, speed: str = "walk",
          mode: str = "terrain", use_heuristic: bool = True) -> AStarResult:
    """Cheapest path from start to goal on the terrain grid.

    use_heuristic=False turns A* into Dijkstra (same path cost, more cells expanded)."""
    if speed not in mdp.speed:
        raise ValueError(f"unknown speed {speed!r}; expected one of {list(mdp.speed)}")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")

    t0 = time.perf_counter()
    start, goal = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    h = (lambda cell: heuristic(cell, goal, speed)) if use_heuristic else (lambda cell: 0.0)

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
            return AStarResult(path, g[goal], expanded, time.perf_counter() - t0, speed, mode)

        cost = step_cost(int(terrain[cell]), speed, mode)
        for _, nxt in neighbors(cell, terrain):
            if nxt in closed:
                continue
            new_g = g[cell] + cost
            if new_g < g.get(nxt, np.inf):
                g[nxt] = new_g
                parent[nxt] = cell
                heapq.heappush(open_heap, (new_g + h(nxt), next(tie), nxt))

    return AStarResult([], np.inf, expanded, time.perf_counter() - t0, speed, mode)


def plan_layout(layout: list[str], speed: str = "walk", mode: str = "terrain") -> AStarResult:
    """Load a text layout (same format as make_world.WORLDS) and plan on it."""
    terrain, start, goal, _, _ = mdp.load_map(layout)
    return astar(terrain, start, goal, speed, mode)


def path_cost(path: list[Cell], terrain: np.ndarray, speed: str = "walk",
              mode: str = "terrain") -> float:
    """Cost of an existing path under a cost mode (e.g. score a shortest path by terrain)."""
    return float(sum(step_cost(int(terrain[cell]), speed, mode) for cell in path[:-1]))


def path_to_actions(path: list[Cell], speed: str = "walk") -> list[tuple[str, str]]:
    """The (direction, speed) actions that walk the path, in the MDP's action format."""
    moves = {v: k for k, v in mdp.direction.items()}
    return [(moves[(b[0] - a[0], b[1] - a[1])], speed) for a, b in zip(path, path[1:])]


def path_to_policy(path: list[Cell], speed: str = "walk") -> dict[Cell, tuple[str, str]]:
    """The path as a policy dict {cell: (direction, speed)}, the same format as
    mdp.policy_extraction, so both planners can be run through the same evaluation."""
    return dict(zip(path[:-1], path_to_actions(path, speed)))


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

    def __init__(self, terrain: np.ndarray, start: Cell, goal: Cell, speed: str = "walk",
                 mode: str = "terrain", name: str | None = None) -> None:
        self.terrain, self.goal, self.speed, self.mode = terrain, tuple(goal), speed, mode
        self.name = name or f"A* {mode} ({speed})"
        self.start = tuple(int(v) for v in start)
        self._cache: dict[Cell, AStarResult] = {}  # plans from each start cell (deterministic)
        first = self._plan(self.start)
        self.plan_time = first.plan_time  # time of the initial plan
        self.reset()

    def _plan(self, cell: Cell) -> AStarResult:
        if cell not in self._cache:
            self._cache[cell] = astar(self.terrain, cell, self.goal, self.speed, self.mode)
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
        return path_to_actions(self.path[i:i + 2], self.speed)[0]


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
                    label=f"{res.mode} A* ({res.speed}), terrain cost "
                          f"{path_cost(res.path, terrain, res.speed):.1f}")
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
    p.add_argument("--speed", choices=list(mdp.speed), default="walk")
    p.add_argument("--mode", choices=[*MODES, "both"], default="both")
    p.add_argument("--plot", action="store_true", help="show the paths on the map")
    p.add_argument("--save", help="save the plot to this file instead of showing it")
    args = p.parse_args(argv)

    if args.world not in mw.WORLDS:
        p.error(f"unknown world {args.world!r}. Available: {', '.join(mw.WORLDS)}")
    terrain, start, goal, rows, _ = mdp.load_map(mw.WORLDS[args.world])
    modes = MODES if args.mode == "both" else (args.mode,)

    results = []
    for mode in modes:
        res = astar(terrain, start, goal, args.speed, mode)
        results.append(res)
        if not res.found:
            print(f"[{mode}] no path from {start} to {goal}")
            continue
        print(f"[{mode}] {len(res.path) - 1} steps, cost {res.cost:.2f} "
              f"(terrain cost {path_cost(res.path, terrain, args.speed):.2f}), "
              f"{res.expanded} cells expanded in {res.plan_time * 1e3:.2f} ms")
        print(f"    tiles crossed: {terrain_counts(res.path, terrain)}")
        print(f"    path: {res.path}")

    if args.plot or args.save:
        import matplotlib.pyplot as plt

        plot_paths(terrain, start, goal, results, title=f"A* on '{args.world}' ({args.speed})")
        if args.save:
            plt.savefig(args.save, dpi=150, bbox_inches="tight")
            print(f"saved plot to {args.save}")
        else:
            plt.show()


if __name__ == "__main__":
    main()
