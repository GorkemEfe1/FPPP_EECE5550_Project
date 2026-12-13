"""
Run one episode headless and measure falls, slips and velocity tracking.
A controller is any callable (data, v_cmd_body, yaw_rate) -> 12 torques with a reset().
It is called every physics step between mj_step1 and mj_step2.
"""

from __future__ import annotations
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Protocol
import mujoco
import numpy as np
from numpy.typing import NDArray
from controller_mpc.model import DEFAULT_POSE, RobotIds, robot_ids

FloatArray = NDArray[np.float64]


class Controller(Protocol):
    def reset(self) -> None: ...

    def __call__(self, data: mujoco.MjData, v_cmd_body: FloatArray, yaw_rate: float = 0.0) -> FloatArray: ...


@dataclass
class EpisodeConfig:
    seconds: float = 10.0
    warmup: float = 2.0  # s; velocity error is measured after this
    cmd_range: tuple[float, float] = (0.3, 0.8)  # m/s, random forward command if none given
    reset_noise: float = 0.05  # rad, random offset on every joint at start
    min_height: float = 0.15  # m; trunk lower than this = fall
    min_upright: float = 0.5  # cos(tilt); below this (~60 deg) = fall
    slip_speed: float = 0.1  # m/s; contact point sliding faster than this = slipping
    slip_min_steps: int = 20  # steps; a slip must last this long to count as an event


@dataclass
class EpisodeResult:
    seed: int
    command_vx: float
    fell: bool
    fall_time: float  # s (= seconds if no fall)
    vel_error: float  # mean |v_body - command| after warm-up
    mean_vx: float
    slip_events: int
    slip_distance: float  # m slid by stance feet
    mean_height: float
    max_tilt_deg: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def foot_slip_speeds(model: mujoco.MjModel, data: mujoco.MjData, ids: RobotIds,
                     jac: FloatArray | None = None) -> FloatArray:
    """Sliding speed of each foot at its ground contact (NaN if not touching the ground).

    Ground = any geom fixed to the world (a flat floor or map tiles). A rolling foot has zero
    speed at its contact point, so this measures real sliding only.
    """
    jac = np.zeros((3, model.nv)) if jac is None else jac
    out = np.full(4, np.nan)
    for i in range(data.ncon):
        c = data.contact[i]
        if model.geom_bodyid[c.geom1] == 0:
            other = c.geom2
        elif model.geom_bodyid[c.geom2] == 0:
            other = c.geom1
        else:
            continue  # not a ground contact
        hit = np.nonzero(ids.foot_geoms == other)[0]
        if not hit.size:
            continue  # ground touched by something other than a foot
        mujoco.mj_jac(model, data, jac, None, c.pos, int(model.geom_bodyid[other]))
        out[hit[0]] = float(np.linalg.norm((jac @ data.qvel)[:2]))
    return out


def reset_state(model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator,
                noise: float) -> None:
    """Standing pose from the 'home' keyframe plus a little random joint noise."""
    ids = robot_ids(model)
    mujoco.mj_resetData(model, data)
    data.qpos[:] = ids.home_qpos
    data.qpos[7:] = DEFAULT_POSE + rng.uniform(-noise, noise, 12)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def run_episode(model: mujoco.MjModel, controller: Controller, seed: int,
                cfg: EpisodeConfig | None = None, command_vx: float | None = None,
                on_step: Callable[[mujoco.MjData, int], None] | None = None) -> EpisodeResult:
    """Run one seeded episode (same seed = same run). on_step(data, k) runs after each step."""
    cfg = cfg or EpisodeConfig()
    rng = np.random.default_rng(seed)
    vx_cmd = float(rng.uniform(*cfg.cmd_range)) if command_vx is None else command_vx
    data = mujoco.MjData(model)
    reset_state(model, data, rng, cfg.reset_noise)
    controller.reset()
    ids = robot_ids(model)
    cmd = np.array([vx_cmd, 0.0])
    dt = model.opt.timestep
    n_steps = int(round(cfg.seconds / dt))
    warm = int(round(cfg.warmup / dt))
    jac = np.zeros((3, model.nv))
    slip_run = np.zeros(4, dtype=int)
    slip_events = 0
    slip_distance = 0.0
    vel_err: list[float] = []
    vxs: list[float] = []
    heights: list[float] = []
    max_tilt = 0.0
    fell, fall_time = False, cfg.seconds
    for k in range(n_steps):
        mujoco.mj_step1(model, data)
        data.ctrl[:] = controller(data, cmd, 0.0)
        mujoco.mj_step2(model, data)
        if on_step is not None:
            on_step(data, k)
        # Fall check
        rot = data.xmat[ids.trunk].reshape(3, 3)
        upright = float(rot[2, 2])
        max_tilt = max(max_tilt, float(np.degrees(np.arccos(np.clip(upright, -1.0, 1.0)))))
        if data.qpos[2] < cfg.min_height or upright < cfg.min_upright:
            fell, fall_time = True, (k + 1) * dt
            break
        # Slips: count events and total sliding distance
        speeds = foot_slip_speeds(model, data, ids, jac)
        slipping = np.nan_to_num(speeds, nan=0.0) > cfg.slip_speed
        for leg in range(4):
            if slipping[leg]:
                slip_run[leg] += 1
                if slip_run[leg] == cfg.slip_min_steps:
                    slip_events += 1
                slip_distance += speeds[leg] * dt
            else:
                slip_run[leg] = 0
        # Tracking, after warm-up
        if k >= warm:
            v_body = rot.T @ data.qvel[0:3]
            vel_err.append(float(np.hypot(v_body[0] - vx_cmd, v_body[1])))
            vxs.append(float(v_body[0]))
            heights.append(float(data.qpos[2]))
    return EpisodeResult(
        seed=seed,
        command_vx=vx_cmd,
        fell=fell,
        fall_time=fall_time,
        vel_error=float(np.mean(vel_err)) if vel_err else float("nan"),
        mean_vx=float(np.mean(vxs)) if vxs else float("nan"),
        slip_events=slip_events,
        slip_distance=slip_distance,
        mean_height=float(np.mean(heights)) if heights else float("nan"),
        max_tilt_deg=max_tilt,
    )