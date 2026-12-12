""" Tests of the random map generator. """

from __future__ import annotations

import numpy as np
import pytest

import Planner.MDP_Planner as mdp
from scripts.random_maps import MapConfig, random_layout, random_layouts, reachable


def test_same_seed_same_map():
    assert random_layout(7) == random_layout(7)
    assert random_layout(7) != random_layout(8)


@pytest.mark.parametrize("seed", range(30))
def test_maps_are_valid_and_solvable(seed):
    cfg = MapConfig()
    layout = random_layout(seed, cfg)
    assert len(layout) == cfg.rows and all(len(r) == cfg.cols for r in layout)
    assert layout[cfg.rows - 1][0] == "S" and layout[0][cfg.cols - 1] == "G"
    assert reachable(layout)
    terrain, *_ = mdp.load_map(layout)  # only known tile types
    assert (terrain == mdp.I).mean() >= cfg.ice - 0.05


def test_reachable_detects_a_wall():
    assert not reachable(["S.o..",
                          "..o.G",
                          "..o.."])
    assert reachable(["S.o..",
                      "....G"])


def test_obstacle_heavy_maps_still_solvable():
    cfg = MapConfig(obstacles=0.3)
    for s in range(5):
        assert reachable(random_layout(s, cfg))


def test_random_layouts_names():
    maps = random_layouts(3, seed=10)
    assert list(maps) == ["random_10", "random_11", "random_12"]
    assert np.all([reachable(m) for m in maps.values()])
