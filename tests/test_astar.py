""" Unit tests of the A* baseline planner. """

from __future__ import annotations

import heapq

import numpy as np
import pytest

import Planner.AStar_Planner as A
import Planner.MDP_Planner as mdp
import scripts.make_world as mw


def dijkstra_cost(terrain, start, goal, speed, mode):
    """Reference cheapest-path cost, written separately from the planner."""
    rows, cols = terrain.shape
    dist = np.full((rows, cols), np.inf)
    dist[start] = 0.0
    heap = [(0.0, start)]
    while heap:
        d, (r, c) = heapq.heappop(heap)
        if d > dist[r, c]:
            continue
        cost = A.step_cost(int(terrain[r, c]), speed, mode)
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and d + cost < dist[nr, nc]:
                dist[nr, nc] = d + cost
                heapq.heappush(heap, (d + cost, (nr, nc)))
    return dist[goal]


def assert_valid_path(path, start, goal, shape):
    assert path[0] == tuple(start) and path[-1] == tuple(goal)
    for (r0, c0), (r1, c1) in zip(path, path[1:]):
        assert abs(r0 - r1) + abs(c0 - c1) == 1  # one 4-connected step
        assert 0 <= r1 < shape[0] and 0 <= c1 < shape[1]


@pytest.mark.parametrize("speed", list(mdp.speed))
def test_open_ground_is_manhattan(speed):
    layout = ["S.....",
              "......",
              ".....G"]
    res = A.plan_layout(layout, speed=speed)
    assert res.found
    assert len(res.path) - 1 == 2 + 5
    assert res.cost == pytest.approx(7 * mw.TILE / mdp.speed[speed])


def test_terrain_mode_detours_around_ice_shortest_does_not():
    layout = [".......",
              "S.ii..G"]
    terrain, start, goal, _, _ = mdp.load_map(layout)

    shortest = A.astar(terrain, start, goal, mode="shortest")
    assert A.terrain_counts(shortest.path, terrain)["ice"] == 2  # straight through

    safe = A.astar(terrain, start, goal, mode="terrain")
    assert_valid_path(safe.path, start, goal, terrain.shape)
    assert A.terrain_counts(safe.path, terrain)["ice"] == 0
    assert safe.cost < A.path_cost(shortest.path, terrain)


def test_goal_on_start_is_zero_cost():
    terrain = np.zeros((3, 3), dtype=int)
    res = A.astar(terrain, (1, 1), (1, 1))
    assert res.path == [(1, 1)] and res.cost == 0.0


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("mode", A.MODES)
def test_matches_dijkstra_on_random_maps(seed, mode):
    rng = np.random.default_rng(seed)
    rows, cols = rng.integers(4, 15, size=2)
    terrain = rng.choice([mdp.norm, mdp.M, mdp.I], size=(rows, cols), p=[0.5, 0.25, 0.25])
    start = (int(rng.integers(rows)), int(rng.integers(cols)))
    goal = (int(rng.integers(rows)), int(rng.integers(cols)))
    speed = str(rng.choice(list(mdp.speed)))

    res = A.astar(terrain, start, goal, speed, mode)
    assert_valid_path(res.path, start, goal, terrain.shape)
    assert res.cost == pytest.approx(dijkstra_cost(terrain, start, goal, speed, mode))
    assert res.cost == pytest.approx(A.path_cost(res.path, terrain, speed, mode))

    # the heuristic may only save work, never change the answer
    dij = A.astar(terrain, start, goal, speed, mode, use_heuristic=False)
    assert dij.cost == pytest.approx(res.cost)
    assert res.expanded <= dij.expanded


def test_policy_uses_mdp_actions_and_reaches_goal():
    terrain, start, goal, rows, cols = mdp.load_map(mw.WORLDS["path"])
    res = A.astar(terrain, start, goal, speed="walk")
    policy = A.path_to_policy(res.path, "walk")
    assert set(policy.values()) <= set(mdp.actions)

    cell = tuple(int(v) for v in start)
    for _ in range(rows * cols):
        if cell == goal:
            break
        d, _ = policy[cell]
        cell = mdp.next_cell(*cell, d, rows, cols)
    assert cell == goal


def test_waypoints_are_tile_centres():
    terrain, start, goal, rows, _ = mdp.load_map(mw.WORLDS["path"])
    res = A.astar(terrain, start, goal)
    wps = A.path_to_waypoints(res.path, rows)
    assert len(wps) == len(res.path)
    for (r, c), (x, y) in zip(res.path, wps):
        assert mdp.robot_pos(x, y, rows) == (r, c)


def test_bad_arguments():
    terrain = np.zeros((2, 2), dtype=int)
    with pytest.raises(ValueError):
        A.astar(terrain, (0, 0), (1, 1), speed="sprint")
    with pytest.raises(ValueError):
        A.astar(terrain, (0, 0), (1, 1), mode="risky")
