""" Tests of the grid evaluation and the A* replanning agent. """

from __future__ import annotations

import numpy as np
import pytest

import Planner.AStar_Planner as A
import Planner.MDP_Planner as mdp
from Planner.evaluate import evaluate, head_to_head, rollout, summarize

# a world where every step goes exactly where it was told
CERTAIN = {t: {s: {"intended": 1.0, "drift left": 0.0, "drift right": 0.0, "fall": 0.0}
               for s in mdp.speed} for t in mdp.uncertainty}


def test_rollout_without_slips_follows_the_plan():
    terrain, start, goal, _, _ = mdp.load_map(["S...",
                                               "..o.",
                                               "...G"])
    agent = A.AStarAgent(terrain, start, goal)
    r = rollout(agent, terrain, start, goal, np.random.default_rng(0), CERTAIN)
    assert r["outcome"] == "goal"
    assert r["steps"] == len(agent.path) - 1
    assert r["replans"] == 0
    assert r["time"] == pytest.approx(r["steps"] / mdp.speed["walk"])


def test_astar_agent_replans_after_a_slip():
    terrain, start, goal, _, _ = mdp.load_map(["....",
                                               "S..G",
                                               "...."])
    agent = A.AStarAgent(terrain, start, goal)
    assert agent.act((1, 0)) == ("right", "walk")
    assert agent.replans == 0
    d, _ = agent.act((0, 1))  # slipped up, off the planned row
    assert agent.replans == 1
    assert d in ("right", "down")  # both are on a cheapest path from (0, 1)
    assert agent.path[0] == (0, 1) and agent.path[-1] == goal


def test_astar_never_steps_on_obstacles():
    terrain, start, goal, _, _ = mdp.load_map(["S.o.G",
                                               "..o..",
                                               "....."])
    res = A.astar(terrain, start, goal)
    assert all(terrain[c] != mdp.OBS for c in res.path)
    assert len(res.path) - 1 == 8


def test_evaluate_small():
    layouts = {"a": ["S.i.G", "....."], "b": ["S..", ".o.", "..G"]}
    ep_rows, plan_rows = evaluate(layouts, episodes=20, slip_scales=(1.0, 2.0), progress=False)
    assert len(ep_rows) == 2 * 2 * 4 * 20
    summary = summarize(ep_rows, plan_rows)
    assert len(summary) == 2 * 4
    for r in summary:
        assert r["success"] + r["fell"] + r["timeout"] == pytest.approx(1.0)
    h2h = head_to_head(ep_rows)
    assert all(r["better"] + r["tie"] + r["worse"] == 2 for r in h2h)


def test_evaluation_is_repeatable():
    layouts = {"a": ["S.ii.G", "......"]}
    a, _ = evaluate(layouts, episodes=10, progress=False)
    b, _ = evaluate(layouts, episodes=10, progress=False)
    assert a == b
