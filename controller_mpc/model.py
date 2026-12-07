""" Load Go1 model and set it up for torque control. """

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import mujoco
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

LEG_NAMES = ("FR", "FL", "RR", "RL")  # Go1 leg order used everywhere
DEFAULT_POSE = np.array([0.0, 0.9, -1.8] * 4)  # standing joint angles: hip, thigh, knee
TORQUE_LIMIT = np.array([23.7, 23.7, 35.55] * 4)  # Nm: hip, thigh, knee

ROOT = Path(__file__).resolve().parents[1]  # repo root


def scene_path(robot: str = "go1") -> Path:
    """Flat-floor scene used by load_model and the tests."""
    path = ROOT / "models" / robot / "worlds" / "test.world.xml"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    return path


@dataclass
class SimConfig:
    timestep: float = 0.001  # s
    friction: float = 0.6  # floor friction, used by load_model only
    impratio: float = 1.0  # MuJoCo contact setting the controller was tuned with


def make_torque_controlled(model: mujoco.MjModel, cfg: SimConfig) -> None:
    """Set physics options and turn the position servos into torque motors (ctrl = torque)."""
    model.opt.timestep = cfg.timestep
    model.opt.impratio = cfg.impratio
    model.actuator_gainprm[:, :] = 0.0
    model.actuator_gainprm[:, 0] = 1.0
    model.actuator_biasprm[:, :] = 0.0
    model.actuator_ctrlrange[:, 0] = -TORQUE_LIMIT
    model.actuator_ctrlrange[:, 1] = TORQUE_LIMIT
    model.actuator_ctrllimited[:] = 1


def load_model(cfg: SimConfig | None = None) -> mujoco.MjModel:
    """Go1 on a flat floor; every geom gets cfg.friction. For tile maps use load_world."""
    cfg = cfg or SimConfig()
    model = mujoco.MjModel.from_xml_path(str(scene_path()))
    make_torque_controlled(model, cfg)
    model.geom_friction[:, 0] = cfg.friction  # MuJoCo takes the max of two geoms: set all
    return model


def load_world(path: str | Path, cfg: SimConfig | None = None) -> mujoco.MjModel:
    """Go1 + a map world. Friction is left as written in the file (per tile)."""
    cfg = cfg or SimConfig()
    model = mujoco.MjModel.from_xml_path(str(path))
    make_torque_controlled(model, cfg)
    return model


def tile_friction_lookup(model: mujoco.MjModel, default: float = 0.6):
    """Return mu_at(x, y): friction of the tile under (x, y), or `default` off the map."""
    ids = [g for g in range(model.ngeom) if (model.geom(g).name or "").startswith("tile_")]
    centers = model.geom_pos[ids, :2]  # tiles belong to the world body, so this is world xy
    half = model.geom_size[ids, :2]
    mus = model.geom_friction[ids, 0]

    def mu_at(x: float, y: float) -> float:
        inside = np.all(np.abs(centers - (x, y)) <= half, axis=1)
        return float(mus[inside].min()) if inside.any() else default  # on a seam: the lower one

    return mu_at


@dataclass
class RobotIds:
    trunk: int
    foot_geoms: NDArray[np.int_]  # (4,) foot sphere geoms
    foot_sites: NDArray[np.int_]  # (4,) foot centre sites
    leg_dofs: NDArray[np.int_]  # (4, 3) qvel indices of each leg's joints
    home_qpos: FloatArray


def robot_ids(model: mujoco.MjModel) -> RobotIds:
    leg_dofs = np.array([[6 + 3 * i + j for j in range(3)] for i in range(4)])  # after base (6)
    return RobotIds(
        trunk=model.body("trunk").id,
        foot_geoms=np.array([model.geom(n).id for n in LEG_NAMES]),
        foot_sites=np.array([model.site(n).id for n in LEG_NAMES]),
        leg_dofs=leg_dofs,
        home_qpos=model.key("home").qpos.copy(),
    )


def total_mass(model: mujoco.MjModel) -> float:
    return float(model.body_mass[1:].sum())  # body 0 is the world


def composite_inertia(model: mujoco.MjModel, qpos: FloatArray) -> tuple[float, FloatArray]:
    """Mass and inertia of the whole robot about its CoM, legs frozen at qpos (body frame).

    This is the single rigid body the MPC uses.
    """
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.qpos[:3] = 0.0
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]  # upright, so world frame = body frame
    mujoco.mj_forward(model, data)
    mass = total_mass(model)
    com = data.subtree_com[1].copy()
    inertia = np.zeros((3, 3))
    for b in range(1, model.nbody):
        m = model.body_mass[b]
        rot = data.ximat[b].reshape(3, 3)  # body's principal axes -> world
        inertia += rot @ np.diag(model.body_inertia[b]) @ rot.T  # own inertia
        r = data.xipos[b] - com
        inertia += m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))  # parallel-axis term
    return mass, inertia
