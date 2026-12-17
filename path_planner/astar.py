"""
A* planners for the Go1 friction maps: three cost models in one file.

Loads maps the same way as the MDP planner (path_planner/mdp.py) and plans on the same
4-connected grid, so the planners can be compared tile for tile. Obstacle tiles ("o") are
blocked. Every version plans as if each step succeeds; when the robot slips off the planned
path, AStarAgent plans again from wherever it ended up.

Cost models (the `cost` argument):

  normal   time to cross the tile, TILE / speed. Ignores mud and ice.
  terrain  time + the mud/ice penalty, i.e. -mdp.reward(terrain, speed).
  risk     time + mud/ice penalty + 100 x P(fall | terrain, speed), using the MDP's numbers.

"normal" and "terrain" move at one fixed speed for the whole path (slow, walk or fast).
"risk" picks the cheapest speed for each terrain itself (fast on normal ground, walk on mud,
slow on ice), so it takes no speed.

Like the MDP's reward, a step is charged by the tile the robot is leaving.

Heuristic: Manhattan distance x the cheapest possible step for that cost model, so it never
overestimates and the path found is the cheapest one.

Planner names (for scripts that take --planner, see make_agent):
  astar-slow, astar-walk, astar-fast                       normal
  astar-terrain-slow, astar-terrain-walk, astar-terrain-fast
  astar-risk

Run from the repo root:
    python -m path_planner.astar                          # normal A*, all three speeds, "path" world
    python -m path_planner.astar maze --plot
    python -m path_planner.astar maze --cost terrain --speed fast
    python -m path_planner.astar maze --cost risk --plot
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
COSTS = ("normal", "terrain", "risk")
FALL_COST = 100  # same as the MDP's fall penalty
RISK_SPEED = "per-terrain"  # the speed label used for risk-aware results


@dataclass
class AStarResult:
    path: list[Cell]  # start .. goal, inclusive; empty if the goal can't be reached
    cost: float  # total cost of the path
    expanded: int  # number of cells popped from the open list
    plan_time: float  # seconds spent searching
    speed: str  # fixed speed, or RISK_SPEED for the risk-aware version
    cost_model: str = "normal"

    @property
    def found(self) -> bool:
        return bool(self.path)


# ---------------------------------------- step costs----------------------------------
def _check(cost: str, speed: str) -> None:
    if cost not in COSTS:
        raise ValueError(f"unknown cost {cost!r}; expected one of {list(COSTS)}")
    if cost != "risk" and speed not in mdp.speed:
        raise ValueError(f"unknown speed {speed!r}; expected one of {list(mdp.speed)}")


def risk_cost(t: int, s: str) -> float:
    """Cost of leaving a tile of terrain t at speed s, including the risk of falling."""
    return -mdp.reward(t, s) + FALL_COST*mdp.uncertainty[t][s]["fall"]


# the cheapest speed on each terrain under the risk-aware cost
BEST_SPEED = {t: min(mdp.speed, key=lambda s: risk_cost(t, s)) for t in (mdp.norm, mdp.M, mdp.I)}


def speed_on(t: int, speed: str = "walk", cost: str = "normal") -> str:
    """The speed actually used on terrain t: the fixed speed, or the best one for "risk"."""
    return BEST_SPEED[t] if cost == "risk" else speed


def step_cost(speed: str = "walk", t: int = mdp.norm, cost: str = "normal") -> float:
    """Cost of leaving a tile of terrain t at the given speed ("risk" picks its own speed)."""
    if cost == "normal":
        return mw.TILE/mdp.speed[speed]
    if cost == "terrain":
        return -mdp.reward(t, speed)
    return risk_cost(t, BEST_SPEED[t])


def min_step(speed: str = "walk", cost: str = "normal") -> float:
    """The cheapest possible step: what the heuristic multiplies the distance by."""
    if cost == "risk":
        return min(step_cost(t=t, cost="risk") for t in BEST_SPEED)
    return mw.TILE/mdp.speed[speed]  # normal ground has no penalty


def heuristic(cell: Cell, goal: Cell, speed: str = "walk", cost: str = "normal") -> float:
    """Manhattan distance in tiles times the cheapest possible step."""
    return (abs(cell[0] - goal[0]) + abs(cell[1] - goal[1]))*min_step(speed, cost)


# ---------------------------------------- search----------------------------------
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
          use_heuristic: bool = True, cost: str = "normal") -> AStarResult:
    """Cheapest path from start to goal on the terrain grid under the given cost model.
    use_heuristic=False turns A* into Dijkstra (same path cost, more cells expanded)."""
    _check(cost, speed)
    t0 = time.perf_counter()
    start, goal = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    h_step = min_step(speed, cost) if use_heuristic else 0.0
    label = RISK_SPEED if cost == "risk" else speed

    def h(cell: Cell) -> float:
        return (abs(cell[0] - goal[0]) + abs(cell[1] - goal[1]))*h_step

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
            return AStarResult(path, g[goal], expanded, time.perf_counter() - t0, label, cost)

        c = step_cost(speed, int(terrain[cell]), cost)
        for _, nxt in neighbors(cell, terrain):
            if nxt in closed:
                continue
            new_g = g[cell] + c
            if new_g < g.get(nxt, np.inf):
                g[nxt] = new_g
                parent[nxt] = cell
                heapq.heappush(open_heap, (new_g + h(nxt), next(tie), nxt))

    return AStarResult([], np.inf, expanded, time.perf_counter() - t0, label, cost)


def plan_layout(layout: list[str], speed: str = "walk", cost: str = "normal") -> AStarResult:
    """Load a text layout and plan on it."""
    terrain, start, goal, _, _ = mdp.load_map(layout)
    return astar(terrain, start, goal, speed, cost=cost)


# ---------------------------------------path utilities----------------------------------
def path_cost(path: list[Cell], speed: str = "walk", terrain: np.ndarray | None = None,
              cost: str = "normal") -> float:
    """Cost of walking an existing path. "terrain" and "risk" need the terrain grid."""
    if cost == "normal":
        return (len(path) - 1)*step_cost(speed)
    return float(sum(step_cost(speed, int(terrain[cell]), cost) for cell in path[:-1]))


def path_to_actions(path: list[Cell], speed: str = "walk", terrain: np.ndarray | None = None,
                    cost: str = "normal") -> list[tuple[str, str]]:
    """The (direction, speed) actions that walk the path, in the MDP's action format.
    "risk" needs the terrain grid to pick the speed on each tile."""
    moves = {v: k for k, v in mdp.direction.items()}
    return [(moves[(b[0] - a[0], b[1] - a[1])],
             speed_on(int(terrain[a]), speed, cost) if cost == "risk" else speed)
            for a, b in zip(path, path[1:])]


def path_to_policy(path: list[Cell], speed: str = "walk", terrain: np.ndarray | None = None,
                   cost: str = "normal") -> dict[Cell, tuple[str, str]]:
    """The path as a policy dict {cell: (direction, speed)}, the same format as
    mdp.policy_extraction, so all planners can be run through the same evaluation."""
    return dict(zip(path[:-1], path_to_actions(path, speed, terrain, cost)))


def path_to_waypoints(path: list[Cell], rows: int) -> list[tuple[float, float]]:
    """Tile centres in world metres (x, y), for a path follower in MuJoCo."""
    return [mdp.coord_grid(r, c, rows) for r, c in path]


def terrain_counts(path: list[Cell], terrain: np.ndarray) -> dict[str, int]:
    """How many tiles of each terrain the path stands on (goal tile excluded)."""
    counts = {name: 0 for name in TERRAIN_NAMES.values()}
    for cell in path[:-1]:
        counts[TERRAIN_NAMES[int(terrain[cell])]] += 1
    return counts


def default_name(speed: str = "walk", cost: str = "normal") -> str:
    if cost == "risk":
        return "Risk-aware A*"
    if cost == "terrain":
        return f"Terrain-aware A* ({speed})"
    return f"A* ({speed})"


# ---------------------------------------- agent ------------------------------------------------
class AStarAgent:
    """Follows an A* path; if the robot ends up off the path (it slipped), plans again from
    where it is. act(cell) -> (direction, speed), the same interface as mdp.MDPAgent."""

    def __init__(self, terrain: np.ndarray, start: Cell, goal: Cell, speed: str = "walk",
                 name: str | None = None, cost: str = "normal") -> None:
        _check(cost, speed)
        self.terrain, self.goal, self.speed, self.cost = terrain, tuple(goal), speed, cost
        self.name = name or default_name(speed, cost)
        self.start = tuple(int(v) for v in start)
        self._cache: dict[Cell, AStarResult] = {}  # plans from each start cell (deterministic)
        first = self._plan(self.start)
        self.plan_time = first.plan_time  # time of the initial plan
        self.reset()

    def _plan(self, cell: Cell) -> AStarResult:
        if cell not in self._cache:
            self._cache[cell] = astar(self.terrain, cell, self.goal, self.speed, cost=self.cost)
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
        return path_to_actions(self.path[i:i + 2], self.speed, self.terrain, self.cost)[0]


# name -> (cost model, speed), for scripts that choose a planner by name
PLANNERS = {
    **{f"astar-{s}": ("normal", s) for s in mdp.speed},
    **{f"astar-terrain-{s}": ("terrain", s) for s in mdp.speed},
    "astar-risk": ("risk", "walk"),  # speed unused: risk-aware picks its own per terrain
}


def make_agent(planner: str, terrain: np.ndarray, start: Cell, goal: Cell) -> AStarAgent:
    """AStarAgent from a planner name such as "astar-slow" or "astar-risk" (see PLANNERS)."""
    if planner not in PLANNERS:
        raise ValueError(f"unknown planner {planner!r}; expected one of {list(PLANNERS)}")
    cost, speed = PLANNERS[planner]
    return AStarAgent(terrain, start, goal, speed, cost=cost)


# ----------------------------------plot---------------------------------------------------
def plot_paths(terrain: np.ndarray, start: Cell, goal: Cell, results: list[AStarResult],
               title: str = "A* paths"):
    """Draw the terrain grid with each result's path on top."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(mdp.TERRAIN_COLORS)
    fig, ax = plt.subplots(figsize=(1 + 0.6*terrain.shape[1], 1 + 0.6*terrain.shape[0]))
    ax.imshow(terrain, cmap=cmap, vmin=0, vmax=3)
    for res, color in zip(results, ["#e8a33d", "#d94f70", "#4fa3d9"]):
        if res.found:
            rs, cs = zip(*res.path)
            ax.plot(cs, rs, "-o", color=color, lw=2, ms=4,
                    label=f"{default_name(res.speed, res.cost_model)}, cost {res.cost:.1f}")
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
    p.add_argument("--cost", choices=COSTS, default="normal", help="cost model")
    p.add_argument("--speed", choices=[*mdp.speed, "all"], default="all",
                   help="fixed speed (ignored by --cost risk)")
    p.add_argument("--plot", action="store_true", help="show the paths on the map")
    p.add_argument("--save", help="save the plot to this file instead of showing it")
    args = p.parse_args(argv)

    if args.world not in mw.WORLDS:
        p.error(f"unknown world {args.world!r}. Available: {', '.join(mw.WORLDS)}")
    terrain, start, goal, rows, _ = mdp.load_map(mw.WORLDS[args.world])
    if args.cost == "risk":
        speeds = ["walk"]  # unused
        print(f"speed on each terrain: {({TERRAIN_NAMES[t]: s for t, s in BEST_SPEED.items()})}")
    else:
        speeds = list(mdp.speed) if args.speed == "all" else [args.speed]

    results = []
    for speed in speeds:
        res = astar(terrain, start, goal, speed, cost=args.cost)
        results.append(res)
        label = default_name(res.speed, args.cost)
        if not res.found:
            print(f"[{label}] no path from {start} to {goal}")
            continue
        print(f"[{label}] {len(res.path) - 1} steps, cost {res.cost:.2f}, "
              f"{res.expanded} cells expanded in {res.plan_time*1e3:.2f} ms")
        print(f"    tiles crossed: {terrain_counts(res.path, terrain)}")
        print(f"    path: {res.path}")

    if args.plot or args.save:
        import matplotlib.pyplot as plt

        plot_paths(terrain, start, goal, results, title=f"A* on '{args.world}'")
        if args.save:
            plt.savefig(args.save, dpi=150, bbox_inches="tight")
            print(f"saved plot to {args.save}")
        else:
            plt.show()


if __name__ == "__main__":
    main()