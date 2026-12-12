""" Integration test: a planner drives the Go1 through MuJoCo to the goal. """

from __future__ import annotations

import pytest

import Planner.AStar_Planner as A
import Planner.MDP_Planner as mdp
import scripts.make_world as mw
from Planner.follow import FollowConfig, lane_command, run_in_sim


@pytest.fixture(scope="module")
def corner_world():
    layout = ["...G",
              "S..."]
    return mw.write_world("test_corner", layout), layout


def test_lane_command_points_at_the_next_cell():
    terrain, *_ = mdp.load_map(["S..G"])
    x, y = mdp.coord_grid(0, 0, 1)
    v = lane_command((x, y + 0.1), (0, 0), "right", 0.4, 1, terrain, FollowConfig())
    assert v[0] == pytest.approx(0.4)
    assert v[1] < 0  # pulled back down onto the lane


@pytest.mark.parametrize("make", [
    lambda t, s, g: A.AStarAgent(t, s, g, "walk"),
    lambda t, s, g: mdp.MDPAgent(t, s, g),
])
def test_planner_reaches_goal_in_mujoco(corner_world, make):
    world, layout = corner_world
    terrain, start, goal, _, _ = mdp.load_map(layout)
    res = run_in_sim(world, layout, make(terrain, start, goal))
    assert res.outcome == "goal", res.row()
    assert res.cells[0] == start and res.cells[-1] == goal
    assert res.qp_failures == 0
    assert res.time < 30
