""" Unit tests of the MDP planner. """

from __future__ import annotations

import numpy as np
import pytest

import Planner.MDP_Planner as mdp
import scripts.make_world as mw


def test_load_map_codes_every_tile_type():
    terrain, start, goal, rows, cols = mdp.load_map(["S.mio",
                                                     "....G"])
    assert (rows, cols) == (2, 5)
    assert start == (0, 0) and goal == (1, 4)
    assert list(terrain[0]) == [mdp.norm, mdp.norm, mdp.M, mdp.I, mdp.OBS]


def test_load_map_rejects_unknown_tiles():
    with pytest.raises(ValueError):
        mdp.load_map(["S.x.G"])


@pytest.mark.parametrize("name", list(mw.WORLDS))
def test_every_handmade_world_loads(name):
    terrain, start, goal, _, _ = mdp.load_map(mw.WORLDS[name])
    assert terrain[start] == mdp.norm and terrain[goal] == mdp.norm


def test_obstacles_and_edges_block_moves():
    terrain, *_ = mdp.load_map(["S.o",
                                "..G"])
    assert mdp.next_cell(0, 1, "right", 2, 3, terrain) == (0, 1)  # obstacle
    assert mdp.next_cell(0, 0, "up", 2, 3, terrain) == (0, 0)  # edge
    assert mdp.next_cell(0, 1, "down", 2, 3, terrain) == (1, 1)


@pytest.mark.parametrize("scale", [0.5, 1.0, 1.5, 3.0, 20.0])
def test_transitions_are_distributions(scale):
    terrain, start, goal, rows, cols = mdp.load_map(mw.WORLDS["maze"])
    model = mdp.scaled_uncertainty(scale)
    for cell in [(r, c) for r in range(rows) for c in range(cols) if terrain[r, c] != mdp.OBS]:
        for a in mdp.actions:
            outs = mdp.transition(cell, a, terrain, goal, rows, cols, model)
            assert sum(p for p, _, _ in outs) == pytest.approx(1.0)
            assert all(p >= 0 for p, _, _ in outs)
            assert all(n == mdp.FALLEN or terrain[n] != mdp.OBS for _, n, _ in outs)


def test_scale_one_is_the_nominal_model():
    model = mdp.scaled_uncertainty(1.0)
    for t in mdp.uncertainty:
        for s in mdp.uncertainty[t]:
            for k, v in mdp.uncertainty[t][s].items():
                assert model[t][s][k] == pytest.approx(v)


@pytest.mark.parametrize("name", ["path", "maze", "split"])
def test_fast_value_iteration_matches_original_loop(name):
    terrain, start, goal, rows, cols = mdp.load_map(mw.WORLDS[name])
    v_fast, _ = mdp.value_iteration(terrain, goal, rows, cols, stop_t=1e-9)
    v_ref, _ = mdp.value_iteration_reference(terrain, goal, rows, cols, stop_t=1e-9)
    assert np.allclose(v_fast, v_ref, atol=1e-6)


def test_policy_avoids_ice_when_the_detour_is_cheap():
    layout = [".......",
              "S.iii.G",
              "......."]
    terrain, start, goal, _, _ = mdp.load_map(layout)
    policy, V, _, _ = mdp.plan(terrain, goal)
    path = mdp.greedy_path(policy, terrain, start, goal)
    assert path[-1] == goal
    assert all(terrain[c] != mdp.I for c in path)


def test_policy_goes_fast_on_safe_ground():
    terrain, start, goal, _, _ = mdp.load_map(["S.....G"])
    policy, *_ = mdp.plan(terrain, goal)
    assert all(a == ("right", "fast") for a in policy.values() if a[0] == "right")
    assert policy[start] == ("right", "fast")


def test_coord_grid_and_robot_pos_round_trip():
    rows = 7
    for r in range(rows):
        for c in range(5):
            assert mdp.robot_pos(*mdp.coord_grid(r, c, rows), rows) == (r, c)
