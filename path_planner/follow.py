"""
Drive the Go1 in MuJoCo with a planner, using the convex MPC trot controller.

Any agent with act(cell) -> (direction, speed) works (mdp.MDPAgent, AStarAgent). Every
control tick (10 ms) the follower:
  1. finds the cell under the robot,
  2. asks the agent what to do there (once per cell, so a slip into a new cell is what
     triggers a new decision, exactly as in the grid model),
  3. walks toward the centre of the neighbouring cell in that direction at the planner's speed,
     with a lateral correction that keeps the robot on the line through the cell centres.

The robot turns to face the planned direction and walks forward along it.

An episode ends when the robot reaches the goal cell, falls (trunk too low or tilted), or
times out.
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
from pathlib import Path
import mujoco
import mujoco.viewer
import numpy as np
import path_planner.mdp as mdp
import scripts.make_world as mw
from controller_mpc.controller import MPCController
from controller_mpc.model import DEFAULT_POSE, load_world, robot_ids, tile_friction_lookup
from controller_mpc.mpc import rot_z
from controller_mpc.sim import foot_slip_speeds


@dataclass
class FollowConfig:
    control_dt: float = 0.01  # s between command updates
    lateral_gain: float = 1.5  # 1/s, pulls the robot back onto the lane
    max_lateral: float = 0.25  # m/s cap on the lateral correction
    yaw_gain: float = 2.0  # 1/s, turns the heading toward the planned direction
    max_yaw_rate: float = 1.0  # rad/s
    accel: float = 1.0  # m/s^2, command rate limit (smooths direction changes)
    timeout_factor: float = 4.0  # timeout = factor x (path length / speed) + 10 s
    max_seconds: float = 240.0
    min_height: float = 0.15  # m, trunk lower = fall
    min_upright: float = 0.5  # cos(tilt), lower = fall (~60 deg)
    slip_speed: float = 0.1  # m/s, stance-foot sliding faster than this counts as slipping
    goal_tolerance: float = 0.35  # m from the goal centre; reaching the goal cell is enough too
    reset_noise: float = 0.05  # rad on each joint and 5x that in m on the start xy, per seed


@dataclass
class SimResult:
    world: str
    planner: str
    seed: int
    outcome: str  # "goal", "fell", "timeout"
    time: float  # s of simulated time
    distance: float  # m walked (trunk xy)
    cells: list = field(default_factory=list)  # cells visited, in order
    off_plan_moves: int = 0  # cell changes that were not the commanded direction
    ice_time: float = 0.0  # s spent on ice tiles
    mud_time: float = 0.0
    slip_distance: float = 0.0  # m slid by stance feet
    max_tilt_deg: float = 0.0
    replans: int = 0
    qp_failures: int = 0
    trace: list = field(default_factory=list)  # trunk (x, y) every 0.1 s

    def row(self) -> dict:
        d = self.__dict__.copy()
        d["cells"] = len(self.cells)
        d.pop("trace")
        return d


def _reset_at_start(model, data, ctrl, rng, noise) -> None:
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, max(key, 0))
    data.qpos[7:] = DEFAULT_POSE + rng.uniform(-noise, noise, 12)
    data.qpos[0:2] = model.site("start").pos[:2] + rng.uniform(-5*noise, 5*noise, 2)
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)
    ctrl.reset()


def lane_command(pos, cell, d, s, rows, terrain, cfg: FollowConfig):
    """World-frame xy velocity: speed s toward the neighbour in direction d, plus a pull
    onto the line through the cell centres."""
    rows_, cols = terrain.shape
    target = mdp.next_cell(*cell, d, rows_, cols, terrain)
    tx, ty = mdp.coord_grid(*target, rows)
    cx, cy = mdp.coord_grid(*cell, rows)
    dr, dc = mdp.direction[d]
    along = np.array([dc, -dr], dtype=float)  # grid up (-row) is world +y
    if target == cell:  # blocked: just settle on the cell centre
        return np.clip(cfg.lateral_gain*(np.array([cx, cy]) - pos), -s, s)
    across = np.array([-along[1], along[0]])
    lane_err = float(across @ (np.array([cx, cy]) - pos))
    corr = np.clip(cfg.lateral_gain*lane_err, -cfg.max_lateral, cfg.max_lateral)
    return s*along + corr*across


def run_in_sim(world: str | Path, layout: list[str], agent, cfg: FollowConfig | None = None,
               viewer: bool = False, realtime: bool = True, seed: int = 0) -> SimResult:
    """Run one planner episode in MuJoCo. `layout` must be the layout the world was built from.
    The seed sets a small random offset of the start pose (seed 0 = no offset)."""
    cfg = cfg or FollowConfig()
    world = Path(world)
    terrain, start, goal, rows, cols = mdp.load_map(layout)
    model = load_world(world)
    data = mujoco.MjData(model)
    ctrl = MPCController(model, mu_at=tile_friction_lookup(model, default=0.6))
    ids = robot_ids(model)
    _reset_at_start(model, data, ctrl, np.random.default_rng(seed), cfg.reset_noise if seed else 0.0)
    agent.reset()

    dt = model.opt.timestep
    sub = max(1, int(round(cfg.control_dt / dt)))
    first = agent.act(start)
    nominal = len(getattr(agent, "path", [])) or (abs(goal[0] - start[0]) + abs(goal[1] - start[1]) + 1)
    limit = min(cfg.max_seconds, cfg.timeout_factor*nominal*mw.TILE/mdp.speed[first[1]] + 10.0)
    gx, gy = mdp.coord_grid(*goal, rows)

    name = world.name.removesuffix(".world.xml")
    res = SimResult(name, getattr(agent, "name", "agent"), seed, "timeout", 0.0, 0.0)
    cell = tuple(start)
    action = first
    res.cells.append(cell)
    v_cmd = np.zeros(2)
    last_xy = data.qpos[:2].copy()
    jac = np.zeros((3, model.nv))

    handle = None
    if viewer:
        handle = mujoco.viewer.launch_passive(model, data)
        with handle.lock():
            handle.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            handle.cam.lookat[:] = data.qpos[:3]
            handle.cam.distance, handle.cam.elevation = 3.5, -35.0
        cam_prev = data.qpos[:3].copy()

    try:
        t = 0.0
        while t < limit:
            if handle is not None and not handle.is_running():
                break
            wall0 = time.perf_counter() if handle is not None else 0.0
            pos = data.qpos[:2].copy()
            now = mdp.robot_pos(*pos, rows)
            now = (min(max(now[0], 0), rows-1), min(max(now[1], 0), cols-1))
            if now!= cell and terrain[now]!= mdp.OBS:
                expected = mdp.next_cell(*cell, action[0], rows, cols, terrain)
                res.off_plan_moves += now != expected
                cell = now
                res.cells.append(cell)
                if cell!= goal:
                    action = agent.act(cell)
            if cell == goal or np.hypot(pos[0] - gx, pos[1] - gy) < cfg.goal_tolerance:
                res.outcome = "goal"
                break

            v_des = lane_command(pos, cell, action[0], mdp.speed[action[1]], rows, terrain, cfg)
            step = cfg.accel*cfg.control_dt
            dv = v_des - v_cmd
            n = np.linalg.norm(dv)
            v_cmd = v_cmd + (dv if n <= step else dv*step/n)
            yaw = float(ctrl._state(data)[2])
            # row decreasing is world +y
            dr, dc = mdp.direction[action[0]]
            # wrap to [-pi, pi] 
            yaw_des = np.arctan2(-dr, dc) 
            err = np.arctan2(np.sin(yaw_des - yaw), np.cos(yaw_des - yaw))  
            yaw_rate = float(np.clip(cfg.yaw_gain*err, -cfg.max_yaw_rate, cfg.max_yaw_rate))
            v_body = (rot_z(yaw).T @ np.array([v_cmd[0], v_cmd[1], 0.0]))[:2]

            for _ in range(sub):
                mujoco.mj_step1(model, data)
                data.ctrl[:] = ctrl(data, v_body, yaw_rate)
                mujoco.mj_step2(model, data)
            t += sub*dt
            if len(res.trace) < t/0.1:
                res.trace.append((float(data.qpos[0]), float(data.qpos[1])))

            # bookkeeping
            here = terrain[cell]
            res.ice_time += sub*dt*(here == mdp.I)
            res.mud_time += sub*dt*(here == mdp.M)
            speeds = np.nan_to_num(foot_slip_speeds(model, data, ids, jac), nan=0.0)
            res.slip_distance += float(np.sum(speeds[speeds > cfg.slip_speed]))*sub*dt
            res.distance += float(np.linalg.norm(data.qpos[:2] - last_xy))
            last_xy = data.qpos[:2].copy()
            up = float(data.xmat[ids.trunk].reshape(3, 3)[2, 2])
            res.max_tilt_deg = max(res.max_tilt_deg, float(np.degrees(np.arccos(np.clip(up, -1, 1)))))
            if data.qpos[2] < cfg.min_height or up < cfg.min_upright:
                res.outcome = "fell"
                break
            if handle is not None:
                with handle.lock():
                    # follow by the robot's displacement only, so mouse pans/rotations stay
                    handle.cam.lookat[:] += data.qpos[:3] - cam_prev
                cam_prev = data.qpos[:3].copy()
                handle.sync()
                if realtime:
                    time.sleep(max(0.0, sub*dt - (time.perf_counter() - wall0)))
        res.time = t
    finally:
        if handle is not None:
            print(f"episode over ({res.outcome})", flush=True)
            while handle.is_running():
                time.sleep(0.05)
            handle.close()
    res.replans = getattr(agent, "replans", 0)
    res.qp_failures = ctrl.n_qp_fail
    return res