""" Convex MPC with single-rigid-body dynamics assumptions

State x (13): roll, pitch, yaw, position (3), angular velocity (3, world frame),
              linear velocity (3, world frame), gravity (constant -9.81).

Input u (12): ground reaction force on each foot (world frame), 4 x (fx, fy, fz).

QP solved every MPC step:

    min  sum_k ||x_k+1 - x_ref,k+1||_Q^2 + alpha ||u_k||^2

    s.t. 0 <= fz <= f_max   (for stance feet),   
         u = 0              (for swing feet),
         |fx|, |fy| <= mu fz 
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import osqp
import scipy.sparse as sp
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
NX = 13  # state size


def skew(v: FloatArray) -> FloatArray:
    """Skew-symmetric matrix representation of a 3D vector v."""
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def rot_z(yaw: float) -> FloatArray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass
class MPCConfig:
    horizon: int = 10  # MPC horizon length
    dt: float = 0.03  # MPC runs at ~33 Hz
    mass: float = 12.7  # kg; overwritten by the controller from the model
    inertia_body: FloatArray = field(default_factory = lambda: np.diag([0.07, 0.26, 0.28]))
    mu: float = 0.6  # friction coefficient
    inner_pyramid: bool = True  # use mu/sqrt(2) so forces stay inside MuJoCo's round cone
    f_max: float = 180.0  # N per foot
    # state weights: roll pitch yaw | x y z | wx wy wz | vx vy vz | gravity
    q_weights: FloatArray = field(default_factory = lambda: np.array(
            [5.0, 5.0, 10.0, 2.0, 2.0, 50.0, 0.2, 0.2, 0.3, 1.0, 1.0, 0.5, 0.0])
        )
    alpha: float = 1e-6  # force weight


def continuous_dynamics(yaw: float, r_com: FloatArray, mass: float, inertia_body: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Continuous dynamics x_dot = Ax + Bu."""
    R_z = rot_z(yaw)
    A_c = np.zeros((NX, NX))
    A_c[0:3, 6:9] = R_z.T  # Theta_dot = Rz^T omega
    A_c[3:6, 9:12] = np.eye(3)  # p_dot = v
    A_c[11, 12] = 1.0  # vz_dot = gravity
    inv_I = np.linalg.inv(R_z @ inertia_body @ R_z.T)  # inertia rotated by yaw only
    B_c = np.zeros((NX, 12))
    for i in range(4):
        # omega_dot = I^-1 (r x f)
        B_c[6:9, 3*i : 3*i+3] = inv_I @ skew(r_com[i])  
        # v_dot = f/m
        B_c[9:12, 3*i : 3*i+3] = np.eye(3)/mass  
    return A_c, B_c


def discretize(A_c: FloatArray, B_c: FloatArray, dt: float) -> tuple[FloatArray, FloatArray]:
    """Zero-order hold discretization of State Space."""
    eye = np.eye(NX)
    # (A_c)^3 = 0
    A_d = eye + A_c*dt + A_c@A_c*(dt*dt/2.0)
    # (A_c)^2 B_c = 0
    B_d = (eye*dt + A_c*(dt*dt/2.0)) @ B_c
    return A_d, B_d


def friction_constraints(mu: FloatArray, horizon: int) -> sp.csc_matrix:
    """Build the sparse constraint matrix for the friction constraints."""
    mus = np.asarray(mu, dtype=float).reshape(horizon*4)  
    blocks = [np.array(
        [[0.0, 0.0, 1.0],
        [1.0, 0.0, -mu],
        [1.0, 0.0, mu],
        [0.0, 1.0, -mu],
        [0.0, 1.0, mu]]
    ) for mu in mus]
    return sp.csc_matrix(sp.block_diag(blocks))


class ConvexMPC:
    """Convex MPC solved with OSQP."""

    def __init__(self, cfg: MPCConfig | None = None) -> None:
        self.cfg = cfg or MPCConfig()
        # horizon length
        k = self.cfg.horizon
        # total decision-variable count
        self.nu = 12*k
        self._L = np.tile(self.cfg.q_weights, k)
        rows, cols = np.triu_indices(self.nu)
        order = np.lexsort((rows, cols)) 
        self._H_rows, self._H_cols = rows[order], cols[order]
        indptr = np.concatenate([[0], np.cumsum(np.bincount(self._H_cols, minlength=self.nu))])
        self._H_pattern = (self._H_rows.astype(np.int32), indptr.astype(np.int32))
        self._solver: osqp.OSQP | None = None
        self.last_status = ""
        self.U = np.zeros((k, 4, 3)) # all control inputs for the horizon
        self.set_mu(np.full((k, 4), self.cfg.mu))


    def reset(self) -> None:
        self._solver = None
        self.U = np.zeros((self.cfg.horizon, 4, 3))


    def set_mu(self, mu: FloatArray) -> None:
        """Friction per horizon step and foot. Takes effect at the next solve."""
        mu = np.asarray(mu, dtype=float)
        # mu = 0 would change OSQP's sparsity pattern
        if np.any(mu <= 0.0):
            raise ValueError("mu must be > 0")  
        
        if self.cfg.inner_pyramid:
            mu = mu/np.sqrt(2.0)

        # friction constraints matrix
        self._C = friction_constraints(mu, self.cfg.horizon)

        if self._solver is not None:
            self._solver.update(Ax = self._C.data)

    # Compressed Sparse Column
    def _H_csc(self, H: FloatArray) -> sp.csc_matrix:
        vals = H[self._H_rows, self._H_cols]
        return sp.csc_matrix((vals, *self._H_pattern), shape=(self.nu, self.nu))


    def build_qp(self, x0: FloatArray, x_ref: FloatArray, r_com: FloatArray,
                 contacts: NDArray[np.bool_]) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Return (H, g, c_lower, c_high) of the condensed QP."""
        cfg = self.cfg
        # horizon length
        k = cfg.horizon
        yaw = float(x0[2])
        a_mats, b_mats = [], []
        for i in range(k):
            A_c, B_c = continuous_dynamics(yaw, r_com[i], cfg.mass, cfg.inertia_body)
            A_d, B_d = discretize(A_c, B_c, cfg.dt)
            a_mats.append(A_d)
            b_mats.append(B_d)
        # Condensed dynamics: X = A_qp x0 + B_qp U
        A_qp = np.zeros((NX*k, NX))
        B_qp = np.zeros((NX*k, self.nu))
        state_transition = np.eye(NX)

        for i in range(k):
            state_transition = a_mats[i] @ state_transition
            A_qp[NX*i : NX*(i+1)] = state_transition

        for j in range(k):
            blk = b_mats[j]
            B_qp[NX*j : NX*(j+1), 12*j : 12*(j+1)] = blk

            for i in range(j+1, k):
                blk = a_mats[i] @ blk
                B_qp[NX*i : NX*(i+1), 12*j : 12*(j+1)] = blk

        # J(U) = 1/2 U'HU + U'g
        L = self._L
        H = 2.0 * (B_qp.T @ (L[:, None] * B_qp)) + 2.0*cfg.alpha*np.eye(self.nu)
        err = A_qp@x0 - x_ref.reshape(-1)
        g = 2.0 * B_qp.T @ (L*err)
        # Bounds per (step, foot), matching the rows of friction_constraints
        c_low = np.zeros((k, 4, 5))
        c_high = np.zeros((k, 4, 5))
        # fz in [0, f_max]; 0 in swing
        c_high[:, :, 0] = cfg.f_max * contacts.astype(float)  
        # fx - mu fz <= 0
        c_low[:, :, 1] = -np.inf  
        # fx + mu fz >= 0
        c_high[:, :, 2] = np.inf
        # fy - mu fz <= 0  
        c_low[:, :, 3] = -np.inf
        # fy + mu fz >= 0 
        c_high[:, :, 4] = np.inf  
        return H, g, c_low.reshape(-1), c_high.reshape(-1)


    def solve(self, x0: FloatArray, x_ref: FloatArray, r_com: FloatArray, contacts: NDArray[np.bool_]) -> FloatArray:
        """Return the first step's foot forces in world frame acting on the robot."""
        H, g, c_low, c_high = self.build_qp(x0, x_ref, r_com, contacts)
        H_csc = self._H_csc(H)

        if self._solver is None:
            self._solver = osqp.OSQP()
            self._solver.setup(H_csc, g, self._C, c_low, c_high, verbose = False, polishing = False,
                               eps_abs = 1e-7, eps_rel = 1e-7, max_iter = 4000, warm_starting = True)
        else:
            self._solver.update(Px = H_csc.data, q = g, l = c_low, u = c_high)

        res = self._solver.solve(raise_error = False)
        self.last_status = str(res.info.status)

        # only first step's forces are applied
        if res.x is None or not np.all(np.isfinite(res.x)):
            return self.U[0] if self.U.size else np.zeros((4, 3))  # keep last
        
        self.U = res.x.reshape(self.cfg.horizon, 4, 3)
        u0: FloatArray = self.U[0].copy()
        return u0