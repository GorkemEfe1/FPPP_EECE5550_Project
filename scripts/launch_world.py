#!/usr/bin/env python3

""" 
Launches map world, the Go1 at the start site, with the MPC.

    python scripts/launch_world.py                       # stand still on the test world
    python scripts/launch_world.py --command 0.5         # trot forward at 0.5 m/s
    python scripts/launch_world.py --world models/go1/worlds/path.world.xml --command 0.5

The MPC uses the friction of the tile under each foot (0.6 where there are no tiles).
Press F in the viewer to toggle following the robot. If the robot falls, it is reset to the start.
"""

from __future__ import annotations
import argparse
import time
from pathlib import Path
import mujoco
import mujoco.viewer
import numpy as np
from controller_mpc.controller import MPCController
from controller_mpc.model import DEFAULT_POSE, load_world, tile_friction_lookup

ROOT = Path(__file__).resolve().parents[1]
STAND_FOREVER = 1e9  # s; the trot never starts, so all four feet stay in stance


def reset(model: mujoco.MjModel, data: mujoco.MjData, ctrl: MPCController) -> None:
    """Standing pose from the 'home' keyframe, moved to the 'start' site if the world has one."""
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(model, data, max(key, 0))
    data.qpos[7:] = DEFAULT_POSE
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "start") >= 0:
        data.qpos[0:2] = model.site("start").pos[:2]
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0  # torques now; the controller fills these every step
    mujoco.mj_forward(model, data)
    ctrl.reset()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--world", type=Path,
                   default=ROOT / "models" / "go1" / "worlds" / "test.world.xml")
    p.add_argument("--command", type=float, default=0.0,
                   help="forward speed in m/s; 0 = stand still")
    args = p.parse_args(argv)

    model = load_world(args.world)
    data = mujoco.MjData(model)
    ctrl = MPCController(model, mu_at=tile_friction_lookup(model, default=0.6))
    if args.command == 0.0:
        ctrl.cfg.stand_time = STAND_FOREVER  # never start the trot: all four feet stay down
    cmd = np.array([args.command, 0.0])
    dt = model.opt.timestep

    follow = [False]  # a list so the key callback can change it

    def on_key(keycode: int) -> None:
        if keycode == ord("F"):
            follow[0] = not follow[0]

    reset(model, data, ctrl)
    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 2.0, -15.0, 120.0
        viewer.cam.lookat[:] = data.qpos[:3]  # start looking at the robot

        while viewer.is_running():
            t0 = time.perf_counter()
            for _ in range(10):  # 10 physics steps (10 ms) per drawn frame
                mujoco.mj_step1(model, data)
                data.ctrl[:] = ctrl(data, cmd, 0.0)
                mujoco.mj_step2(model, data)
            if data.qpos[2] < 0.15:
                print("fell, resetting", flush=True)
                reset(model, data, ctrl)
            if follow[0]:
                with viewer.lock():
                    viewer.cam.lookat[:] = data.qpos[:3]
            viewer.sync()
            time.sleep(max(0.0, 10 * dt - (time.perf_counter() - t0)))


if __name__ == "__main__":
    main()