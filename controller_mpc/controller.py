""" 
Trot controller: convex MPC for stance legs, Raibert footholds + PD for swing legs. 
The controller reads the true robot state from MuJoCo.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import mujoco
import numpy as np
from numpy.typing import NDArray
from controller_mpc.model import DEFAULT_POSE, TORQUE_LIMIT, RobotIds, composite_inertia, robot_ids
from controller_mpc.mpc import ConvexMPC, MPCConfig, rot_z


FloatArray = NDArray[np.float64]
# FR+RL and FL+RR move together, half a cycle apart
TROT_OFFSETS = np.array([0.0, 0.5, 0.5, 0.0])  


@dataclass
class Gait:
    period: float = 0.30  # s per cycle
    duty: float = 0.5  # fraction of the cycle a foot is on the ground
    offsets: FloatArray = field(default_factory = lambda: TROT_OFFSETS.copy())

    def phase(self, t: float) -> FloatArray:
        """Per-leg phase in [0, 1)."""
        out: FloatArray = np.mod(t/self.period + self.offsets, 1.0)
        return out

    def stance(self, t: float) -> NDArray[np.bool_]:
        """stance while phase < duty."""
        return self.phase(t) < self.duty

    def swing_progress(self, t: float) -> FloatArray:
        """0 at lift-off, 1 at touchdown (only meaningful for swing legs)."""
        out: FloatArray = np.clip((self.phase(t)-self.duty) / (1.0-self.duty), 0.0, 1.0)
        return out

    @property
    def stance_time(self) -> float:
        return self.period*self.duty

    @property
    def swing_time(self) -> float:
        return self.period*(1.0 - self.duty)


@dataclass
class ControllerConfig:
    mpc: MPCConfig = field(default_factory=MPCConfig)
    gait: Gait = field(default_factory=Gait)
    body_height: float = 0.27  # m, target trunk height
    stand_time: float = 0.3  # s with all feet down before trotting
    swing_height: float = 0.08  # m, foot lift
    raibert_k: float = 0.03  # s, foothold correction on velocity error
    swing_kp: FloatArray = field(default_factory = lambda: np.array([500.0, 500.0, 500.0]))
    swing_kd: FloatArray = field(default_factory = lambda: np.array([12.0, 12.0, 12.0]))
    stance_kd_foot: float = 10.0  # N s/m, damps stance-foot sliding
    compensate_joint_friction: bool = True  # cancel the model's joint damping/friction
    accel_limit: float = 1.0  # m/s^2
    touchdown_depth: float = 0.005  # m, swing target slightly below ground for firm contact
    swing_xy_window: tuple[float, float] = (0.0, 1.0)  # part of swing with horizontal motion


def smoothstep(s: float) -> tuple[float, float]:
    """Smoothing function and its derivative."""
    return 3*s*s - 2*s*s*s, 6*s - 6*s*s


class MPCController:
    """Velocity-tracking trot every physics step: tau = ctrl(data, v_cmd_body, yaw_rate)."""

    def __init__(self, model: mujoco.MjModel, cfg: ControllerConfig | None = None, mu_at=None) -> None:
        self.cfg = cfg or ControllerConfig()
        self.model = model
        self.ids: RobotIds = robot_ids(model)
        self.mu_at = mu_at  # optional (x, y) -> friction; None = fixed cfg.mpc.mu
        # Single rigid body: total mass and inertia at the standing pose
        nominal_qpos = self.ids.home_qpos.copy()
        nominal_qpos[7:] = DEFAULT_POSE
        self.cfg.mpc.mass, self.cfg.mpc.inertia_body = composite_inertia(model, nominal_qpos)
        self.mpc = ConvexMPC(self.cfg.mpc)
        # Nominal foot positions (xy, trunk frame) in the standing pose
        data = mujoco.MjData(model)
        data.qpos[:] = nominal_qpos
        data.qpos[:3] = 0.0
        mujoco.mj_forward(model, data)
        self.foot_nominal = data.site_xpos[self.ids.foot_sites][:, :2].copy()
        self.foot_radius = float(model.geom_size[self.ids.foot_geoms[0], 0])
        self._jac = np.zeros((3, model.nv))
        self.reset()


    def reset(self) -> None:
        self.t = 0.0
        self._next_mpc = 0.0
        self.u0 = np.zeros((4, 3))
        # start by carrying the weight evenly
        self.u0[:, 2] = 0.25*self.cfg.mpc.mass*9.81  
        self._was_stance = np.ones(4, dtype=bool)
        self._liftoff = np.zeros((4, 3))
        self._yaw_des: float | None = None
        self.n_qp_fail = 0
        self.mpc.reset()

    # ---------------------------- helpers--------------------------------------
    def _contact_plan(self, t: float) -> NDArray[np.bool_]:
        if t < self.cfg.stand_time:
            return np.ones(4, dtype = bool)
        
        return self.cfg.gait.stance(t-self.cfg.stand_time)


    def _swing_progress(self, t: float) -> FloatArray:
        return self.cfg.gait.swing_progress(t-self.cfg.stand_time)


    def _state(self, data: mujoco.MjData) -> FloatArray:
        """MPC state from MuJoCo: [rpy, CoM, omega_world, v_world, -9.81]."""
        w, x, y, z = data.qpos[3:7]
        roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
        pitch = np.arcsin(np.clip(2*(w*y - z*x), -1.0, 1.0))
        yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
        # rot of body frame relative to world frame
        rot = data.xmat[self.ids.trunk].reshape(3, 3)
        # MPC uses world-frame but MuJoCo gives angular velocity in body-frame
        omega_world = rot @ data.qvel[3:6]  
        # trunk velocity close to the CoM's in world frame
        com_vel = data.qvel[0:3]  
        com = data.subtree_com[1]
        return np.concatenate([[roll, pitch, yaw], com, omega_world, com_vel, [-9.81]])


    def foothold(self, data: mujoco.MjData, leg: int, v_cmd_world: FloatArray, time_to_touchdown: float) -> FloatArray:
        """Raibert heuristic."""
        gait = self.cfg.gait
        yaw = float(self._state(data)[2])
        # Mujoco convention for <freejoint> body frame, already in world frame
        v_world = data.qvel[0:3]
        p_base = data.qpos[0:3]
        hip = p_base + rot_z(yaw) @ np.array([*self.foot_nominal[leg], 0.0])
        p = hip + v_world*time_to_touchdown + 0.5*v_cmd_world*gait.stance_time
        p[:2]+= self.cfg.raibert_k*(v_world[:2] - v_cmd_world[:2])
        # on the ground
        p[2] = self.foot_radius - self.cfg.touchdown_depth 
        return p


    # -------------------------MPC step----------------------------------------
    def _run_mpc(self, data: mujoco.MjData, v_cmd_body: FloatArray, yaw_rate: float) -> None:
        cfg = self.cfg
        k, dt = cfg.mpc.horizon, cfg.mpc.dt
        x0 = self._state(data)
        if self._yaw_des is None:
            self._yaw_des = float(x0[2])

        v_world = rot_z(float(x0[2])) @ np.array([v_cmd_body[0], v_cmd_body[1], 0.0])
        # Reference: constant velocity, fixed height, level body
        x_ref = np.zeros((k, 13))
        for i in range(k):
            t_i = (i+1)*dt
            x_ref[i, 2] = self._yaw_des + yaw_rate*t_i
            x_ref[i, 3:5] = x0[3:5] + v_world[:2]*t_i
            x_ref[i, 5] = cfg.body_height
            x_ref[i, 8] = yaw_rate
            x_ref[i, 9:11] = v_world[:2]
            x_ref[i, 12] = -9.81

        # Contact plan and lever arms over the horizon at predicted touchdowns
        com = x0[3:6]
        contacts = np.zeros((k, 4), dtype = bool)
        r_i = np.zeros((k, 4, 3))
        planned_foot_pos = data.site_xpos[self.ids.foot_sites].copy()
        stance_prev = self._contact_plan(self.t)
        # friction under each foot at each step
        mus = np.full((k, 4), cfg.mpc.mu)  
        for i in range(k):
            contact_i = self._contact_plan(self.t + i*dt)
            for leg in range(4):
                if contact_i[leg] and not stance_prev[leg]:
                    planned_foot_pos[leg] = self.foothold(data, leg, v_world, i*dt)

            contacts[i] = contact_i
            stance_prev = contact_i
            r_i[i] = planned_foot_pos - (com + v_world*(i*dt))

            if self.mu_at is not None:
                mus[i] = [self.mu_at(planned_foot_pos[leg][0], planned_foot_pos[leg][1]) for leg in range(4)]

        if self.mu_at is not None:
            self.mpc.set_mu(mus)
        
        self.u0 = self.mpc.solve(x0, x_ref, r_i, contacts)

        if self.mpc.last_status not in ("solved", "solved inaccurate"):
            self.n_qp_fail+= 1

        self._yaw_des+= yaw_rate*dt


    # -----------------------------1 kHz loop-------------------------------- 
    def __call__(self, data: mujoco.MjData, v_cmd_body: FloatArray, yaw_rate: float = 0.0) -> FloatArray:
        """Return the 12 joint torques for this physics step."""
        cfg = self.cfg
        # Ramp the speed command up from 0 once trotting starts
        speed_max = max(0.0, self.t-cfg.stand_time)*cfg.accel_limit
        speed = float(np.linalg.norm(v_cmd_body))
        if speed > speed_max:
            v_cmd_body = v_cmd_body*(speed_max/speed)

        if self.t >= self._next_mpc-1e-9:
            self._run_mpc(data, v_cmd_body, yaw_rate)
            self._next_mpc+= cfg.mpc.dt

        stance = self._contact_plan(self.t)
        progress = self._swing_progress(self.t)
        yaw = float(self._state(data)[2])
        v_world = rot_z(yaw) @ np.array([v_cmd_body[0], v_cmd_body[1], 0.0])
        tau = np.zeros(12)
        gait = cfg.gait

        for leg in range(4):
            dofs = self.ids.leg_dofs[leg]
            mujoco.mj_jacSite(self.model, data, self._jac, None, int(self.ids.foot_sites[leg]))
            j_leg = self._jac[:, dofs]
            # stance leg control
            if stance[leg]:
                # tau = -J'(f + damping) + bias
                v_foot = self._jac @ data.qvel
                tau[3*leg : 3*leg+3] = (-j_leg.T @ (self.u0[leg]+cfg.stance_kd_foot*v_foot) + data.qfrc_bias[dofs])
            
            # swing leg control
            else:
                if self._was_stance[leg]:
                    self._liftoff[leg] = data.site_xpos[self.ids.foot_sites[leg]].copy()

                phase = float(progress[leg])
                target = self.foothold(data, leg, v_world, (1.0-phase)*gait.swing_time)
                p0 = self._liftoff[leg]
                # Smooth Horizontal motion from lift-off position to target position
                xy_start, xy_end = cfg.swing_xy_window
                sxy = float(np.clip((phase-xy_start)/(xy_end-xy_start), 0.0, 1.0))
                blend_xy, dblend_xy = smoothstep(sxy)
                dblend_xy = dblend_xy/(xy_end-xy_start) if xy_start < phase < xy_end else 0.0
                p_des = p0 + (target - p0)*blend_xy
                v_des = (target - p0)*dblend_xy/gait.swing_time
                # Vertical motion up to swing_height in the first half, down to target in the second
                if phase < 0.5:
                    blend_z, blend_dz = smoothstep(2*phase)
                    p_des[2] = p0[2] + cfg.swing_height*blend_z
                    v_des[2] = 2*cfg.swing_height*blend_dz/gait.swing_time

                else:
                    blend_z, blend_dz = smoothstep(2*phase-1)
                    p_des[2] = p0[2] + cfg.swing_height + (target[2]-p0[2]-cfg.swing_height)*blend_z
                    v_des[2] = 2*(target[2]-p0[2]-cfg.swing_height)*blend_dz/gait.swing_time

                # Cartesian PD on the foot mapped to joint torques
                p_curr = data.site_xpos[self.ids.foot_sites[leg]]
                v_curr = self._jac @ data.qvel
                force = cfg.swing_kp*(p_des-p_curr) + cfg.swing_kd*(v_des-v_curr)
                tau[3*leg : 3*leg+3] = j_leg.T@force + data.qfrc_bias[dofs]

        if cfg.compensate_joint_friction:
            # Cancel the Go1 model's joint damping and friction so the MPC forces reach the ground
            qd = data.qvel[6:]
            tau+= self.model.dof_damping[6:]*qd + self.model.dof_frictionloss[6:]*np.tanh(qd/0.05)

        self._was_stance = stance
        self.t+= self.model.opt.timestep
        tau_out: FloatArray = np.clip(tau, -TORQUE_LIMIT, TORQUE_LIMIT)
        return tau_out