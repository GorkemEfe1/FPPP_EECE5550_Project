"""Integration tests: model loading, the trot and the episode runner."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from controller_mpc.controller import ControllerConfig, Gait, MPCController
from controller_mpc.model import SimConfig, load_model, robot_ids
from controller_mpc.mpc import MPCConfig
from controller_mpc.sim import EpisodeConfig, foot_slip_speeds, reset_state, run_episode


def test_friction_is_applied_to_every_geom() -> None:
    m = load_model(SimConfig(friction=0.2))
    assert np.allclose(m.geom_friction[:, 0], 0.2)


def test_gait_is_a_trot() -> None:
    g = Gait()
    for t in np.linspace(0, 1, 37):
        s = g.stance(t)
        assert s[0] == s[3] and s[1] == s[2] and s[0] != s[1]  # diagonal pairs alternate


def test_slip_speed_is_near_zero_when_standing_still() -> None:
    m = load_model(SimConfig())
    d = mujoco.MjData(m)
    reset_state(m, d, np.random.default_rng(0), 0.0)
    ctrl = MPCController(m)
    ctrl.cfg.stand_time = 10.0  # never start trotting
    for _ in range(500):
        mujoco.mj_step1(m, d)
        d.ctrl[:] = ctrl(d, np.zeros(2))
        mujoco.mj_step2(m, d)
    speeds = foot_slip_speeds(m, d, robot_ids(m))
    assert np.all(np.isfinite(speeds))  # all four feet on the ground
    assert np.all(speeds < 0.01)


@pytest.mark.parametrize("mu", [0.6, 0.2])
def test_mpc_trots_and_tracks_velocity(mu: float) -> None:
    m = load_model(SimConfig(friction=mu))
    ctrl = MPCController(m, ControllerConfig(mpc=MPCConfig(mu=mu)))  # MPC told the floor's mu
    r = run_episode(m, ctrl, seed=0, cfg=EpisodeConfig(seconds=4.0), command_vx=0.5)
    assert not r.fell
    assert r.vel_error < 0.15
    assert ctrl.n_qp_fail == 0


def test_episode_is_deterministic() -> None:
    m = load_model(SimConfig())
    ctrl = MPCController(m)
    cfg = EpisodeConfig(seconds=1.5, warmup=0.5)
    a = run_episode(m, ctrl, seed=3, cfg=cfg)
    b = run_episode(m, ctrl, seed=3, cfg=cfg)
    assert a == b
    assert not a.fell