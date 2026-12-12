#!/usr/bin/env python3

"""
Random friction maps for the planner comparison.

A map is a text layout in the same format as make_world.WORLDS:
  .  normal   m  mud   i  ice   o  obstacle   S  start   G  goal
Start is bottom-left and goal top-right, both on normal ground. Ice and mud are dropped as
random blobs and obstacles as short walls until each covers its share of the map. A map is
only kept if the goal can be reached from the start without crossing an obstacle.

The same seed always gives the same map.

    python scripts/random_maps.py --n 3 --seed 0          # print 3 maps
    python scripts/random_maps.py --n 3 --seed 0 --write  # also write MuJoCo worlds
                                                          # models/go1/worlds/random_<seed>.world.xml
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass

import numpy as np

try:
    import scripts.make_world as mw
except ModuleNotFoundError:  # run as a plain script from scripts/
    import make_world as mw


@dataclass
class MapConfig:
    rows: int = 10
    cols: int = 14
    ice: float = 0.25  # fraction of tiles
    mud: float = 0.10
    obstacles: float = 0.08
    blob_radius: tuple[int, int] = (1, 3)  # tiles
    wall_length: tuple[int, int] = (2, 5)  # tiles
    clear_radius: int = 1  # tiles around start and goal kept as normal ground


def _blob(grid: np.ndarray, rng: np.random.Generator, ch: str, radius: tuple[int, int]) -> None:
    rows, cols = grid.shape
    r0, c0 = rng.integers(rows), rng.integers(cols)
    ry, rx = rng.integers(radius[0], radius[1] + 1, size=2)
    rr, cc = np.ogrid[:rows, :cols]
    inside = ((rr - r0) / (ry + 0.5))**2 + ((cc - c0) / (rx + 0.5))**2 <= 1.0
    grid[inside & (grid == ".")] = ch


def _wall(grid: np.ndarray, rng: np.random.Generator, length: tuple[int, int]) -> None:
    rows, cols = grid.shape
    n = int(rng.integers(length[0], length[1] + 1))
    r, c = rng.integers(rows), rng.integers(cols)
    if rng.random() < 0.5:
        grid[r, c:c + n] = "o"
    else:
        grid[r:r + n, c] = "o"


def reachable(layout: list[str]) -> bool:
    """True if G can be reached from S in 4-connected steps that avoid obstacles."""
    grid = np.array([list(r) for r in layout])
    rows, cols = grid.shape
    start = tuple(np.argwhere(grid == "S")[0])
    goal = tuple(np.argwhere(grid == "G")[0])
    seen, todo = {start}, deque([start])
    while todo:
        r, c = todo.popleft()
        if (r, c) == goal:
            return True
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if (0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] != "o"
                    and (nr, nc) not in seen):
                seen.add((nr, nc))
                todo.append((nr, nc))
    return False


def random_layout(seed: int, cfg: MapConfig | None = None, max_tries: int = 1000) -> list[str]:
    """A random, solvable layout. Same seed and config -> same map."""
    cfg = cfg or MapConfig()
    rng = np.random.default_rng(seed)
    n = cfg.rows*cfg.cols
    start, goal = (cfg.rows - 1, 0), (0, cfg.cols - 1)
    for _ in range(max_tries):
        grid = np.full((cfg.rows, cfg.cols), ".")
        for _ in range(4*n):  # obstacles first so terrain blobs don't hide them
            if (grid == "o").sum() >= cfg.obstacles*n:
                break
            _wall(grid, rng, cfg.wall_length)
        for ch, frac in (("i", cfg.ice), ("m", cfg.mud)):
            for _ in range(4*n):
                if (grid == ch).sum() >= frac*n:
                    break
                _blob(grid, rng, ch, cfg.blob_radius)
        k = cfg.clear_radius
        for r, c in (start, goal):
            grid[max(r - k, 0):r + k + 1, max(c - k, 0):c + k + 1] = "."
        grid[start], grid[goal] = "S", "G"
        layout = ["".join(row) for row in grid]
        if reachable(layout):
            return layout
    raise RuntimeError(f"no solvable map found for seed {seed} in {max_tries} tries")


def random_layouts(n: int, seed: int = 0, cfg: MapConfig | None = None) -> dict[str, list[str]]:
    """{name: layout} for seeds seed .. seed+n-1, named random_<seed>."""
    return {f"random_{s}": random_layout(s, cfg) for s in range(seed, seed + n)}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=5, help="number of maps")
    p.add_argument("--seed", type=int, default=0, help="first seed")
    p.add_argument("--rows", type=int, default=MapConfig.rows)
    p.add_argument("--cols", type=int, default=MapConfig.cols)
    p.add_argument("--ice", type=float, default=MapConfig.ice)
    p.add_argument("--mud", type=float, default=MapConfig.mud)
    p.add_argument("--obstacles", type=float, default=MapConfig.obstacles)
    p.add_argument("--write", action="store_true", help="write MuJoCo world files too")
    args = p.parse_args(argv)

    cfg = MapConfig(args.rows, args.cols, args.ice, args.mud, args.obstacles)
    for name, layout in random_layouts(args.n, args.seed, cfg).items():
        print(f"{name}:")
        print("\n".join("    " + row for row in layout))
        if args.write:
            print(f"    -> {mw.write_world(name, layout).relative_to(mw.ROOT)}")


if __name__ == "__main__":
    main()
