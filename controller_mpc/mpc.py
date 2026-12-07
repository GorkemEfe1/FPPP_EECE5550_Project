""" Convex MPC with single-rigid-body dynamics assumptions

State x (13): roll, pitch, yaw, position (3), angular velocity (3, world),
              linear velocity (3, world), gravity (constant -9.81).
Input u (12): ground reaction force on each foot (world frame), 4 x (fx, fy, fz).

QP solved every MPC step (forces are the only variables, the horizon is condensed):

    min  sum_k ||x_k+1 - x_ref,k+1||_Q^2 + alpha ||u_k||^2
    s.t. 0 <= fz <= f_max      for stance feet,   u = 0 for swing feet
         |fx|, |fy| <= mu fz   (friction pyramid)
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
    """Cross-product matrix: skew(a) @ b == a x b."""
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def rot_z(yaw: float) -> FloatArray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass
class MPCConfig:
    horizon: int = 10  # steps
    dt: float = 0.03  # s per step (MPC runs at ~33 Hz)
    mass: float = 12.7  # kg; overwritten by the controller from the model
    inertia_body: FloatArray = field(default_factory=lambda: np.diag([0.07, 0.26, 0.28]))
    mu: float = 0.6  # friction coefficient (paper value)
    inner_pyramid: bool = True  # use mu/sqrt(2) so forces stay inside MuJoCo's round cone
    f_max: float = 180.0  # N per foot (Go1 knee torque limit / leg lever arm)
    # Q weights: roll pitch yaw | x y z | wx wy wz | vx vy vz | gravity
    q_weights: FloatArray = field(
        default_factory=lambda: np.array(
            [5.0, 5.0, 10.0, 2.0, 2.0, 50.0, 0.2, 0.2, 0.3, 1.0, 1.0, 0.5, 0.0]
        )
    )
    alpha: float = 1e-6  # force weight


def continuous_ab(yaw: float, feet_rel: FloatArray, mass: float,
                  inertia_body: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Continuous dynamics x_dot = A x + B u. feet_rel (4, 3): foot - CoM, world frame."""
    rz = rot_z(yaw)
    ac = np.zeros((NX, NX))
    ac[0:3, 6:9] = rz.T  # Theta_dot = Rz^T omega (small roll/pitch)
    ac[3:6, 9:12] = np.eye(3)  # p_dot = v
    ac[11, 12] = 1.0  # vz_dot gets gravity
    inv_i = np.linalg.inv(rz @ inertia_body @ rz.T)  # inertia rotated by yaw only
    bc = np.zeros((NX, 12))
    for i in range(4):
        bc[6:9, 3*i: 3*i + 3] = inv_i @ skew(feet_rel[i])  # omega_dot = I^-1 (r x f)
        bc[9:12, 3*i : 3*i + 3] = np.eye(3) / mass  # v_dot = f / m
    return ac, bc


def discretize(ac: FloatArray, bc: FloatArray, dt: float) -> tuple[FloatArray, FloatArray]:
    """Exact zero-order hold. The exponential series ends after dt^2 terms for this model."""
    eye = np.eye(NX)
    a = eye + ac*dt + ac @ ac * (dt*dt/2.0)
    b = (eye*dt + ac*(dt*dt/2.0)) @ bc
    return a, b


def friction_constraints(mu: FloatArray, horizon: int) -> sp.csc_matrix:
    """Rows per step and foot: fz, fx - mu fz, fx + mu fz, fy - mu fz, fy + mu fz.
    mu (horizon, 4): one value per step and foot."""
    mus = np.asarray(mu, dtype=float).reshape(horizon * 4)  # order: step-major, then foot
    blocks = [np.array([
        [0.0, 0.0, 1.0],
        [1.0, 0.0, -m],
        [1.0, 0.0, m],
        [0.0, 1.0, -m],
        [0.0, 1.0, m],
    ]) for m in mus]
    return sp.csc_matrix(sp.block_diag(blocks))


class ConvexMPC:
    """Condensed convex MPC solved with OSQP. Call ``solve`` at the MPC rate."""

    def __init__(self, cfg: MPCConfig | None = None) -> None:
        self.cfg = cfg or MPCConfig()
        n = self.cfg.horizon
        self.nu = 12 * n
        self._q_diag = np.tile(self.cfg.q_weights, n)
        # Dense upper-triangular pattern for P, so OSQP can update its values in place.
        rows, cols = np.triu_indices(self.nu)
        order = np.lexsort((rows, cols))  # column-major order, as CSC needs
        self._p_rows, self._p_cols = rows[order], cols[order]
        indptr = np.concatenate([[0], np.cumsum(np.bincount(self._p_cols, minlength=self.nu))])
        self._p_pattern = (self._p_rows.astype(np.int32), indptr.astype(np.int32))
        self._solver: osqp.OSQP | None = None
        self.last_status = ""
        self.last_forces = np.zeros((n, 4, 3))
        self.set_mu(np.full((n, 4), self.cfg.mu))  # same mu for every foot until set_mu


    def reset(self) -> None:
        """Start fresh (no warm start from a previous episode)."""
        self._solver = None
        self.last_forces = np.zeros((self.cfg.horizon, 4, 3))


    def set_mu(self, mu: FloatArray) -> None:
        """Friction per horizon step and foot, shape (horizon, 4). Takes effect at the next solve."""
        mu = np.asarray(mu, dtype=float)
        if np.any(mu <= 0.0):
            raise ValueError("mu must be > 0")  # mu = 0 would change OSQP's sparsity pattern
        if self.cfg.inner_pyramid:
            mu = mu / np.sqrt(2.0)
        self._a_con = friction_constraints(mu, self.cfg.horizon)
        if self._solver is not None:
            self._solver.update(Ax=self._a_con.data)  # same pattern, new numbers


    def _p_csc(self, p: FloatArray) -> sp.csc_matrix:
        vals = p[self._p_rows, self._p_cols]
        return sp.csc_matrix((vals, *self._p_pattern), shape=(self.nu, self.nu))


    def build_qp(self, x0: FloatArray, x_ref: FloatArray, feet_rel: FloatArray,
                 contacts: NDArray[np.bool_]) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Return (P, q, lower, upper) of the condensed QP.
        x_ref (N, 13): reference states x_1..x_N.  feet_rel (N, 4, 3): lever arms per step.
        contacts (N, 4): True where a foot is planned to be in stance.
        """
        cfg = self.cfg
        n = cfg.horizon
        yaw = float(x0[2])
        a_mats, b_mats = [], []
        for k in range(n):
            ac, bc = continuous_ab(yaw, feet_rel[k], cfg.mass, cfg.inertia_body)
            a, b = discretize(ac, bc, cfg.dt)
            a_mats.append(a)
            b_mats.append(b)
        # Condensed dynamics: X = Aqp x0 + Bqp U
        aqp = np.zeros((NX * n, NX))
        bqp = np.zeros((NX * n, self.nu))
        phi = np.eye(NX)
        for k in range(n):
            phi = a_mats[k] @ phi
            aqp[NX*k : NX*(k + 1)] = phi
        for j in range(n):
            blk = b_mats[j]
            bqp[NX*j : NX*(j + 1), 12*j : 12*(j + 1)] = blk
            for k in range(j + 1, n):
                blk = a_mats[k] @ blk
                bqp[NX*k : NX*(k + 1), 12*j : 12*(j + 1)] = blk
        # Cost: 1/2 U'PU + q'U  with  P = 2(Bqp' L Bqp + alpha I),  q = 2 Bqp' L (Aqp x0 - x_ref)
        lq = self._q_diag
        p = 2.0 * (bqp.T @ (lq[:, None] * bqp)) + 2.0 * cfg.alpha * np.eye(self.nu)
        err = aqp @ x0 - x_ref.reshape(-1)
        q = 2.0 * bqp.T @ (lq * err)
        # Bounds per (step, foot), matching the rows of friction_constraints
        lo = np.zeros((n, 4, 5))
        hi = np.zeros((n, 4, 5))
        hi[:, :, 0] = cfg.f_max * contacts.astype(float)  # fz in [0, f_max]; 0 in swing
        lo[:, :, 1] = -np.inf  # fx - mu fz <= 0
        hi[:, :, 2] = np.inf  # fx + mu fz >= 0
        lo[:, :, 3] = -np.inf  # fy - mu fz <= 0
        hi[:, :, 4] = np.inf  # fy + mu fz >= 0
        return p, q, lo.reshape(-1), hi.reshape(-1)

    def solve(self, x0: FloatArray, x_ref: FloatArray, feet_rel: FloatArray,
              contacts: NDArray[np.bool_]) -> FloatArray:
        """Return the first step's foot forces (4, 3), world frame, acting on the robot."""
        p, q, lo, hi = self.build_qp(x0, x_ref, feet_rel, contacts)
        p_csc = self._p_csc(p)
        if self._solver is None:
            self._solver = osqp.OSQP()
            self._solver.setup(p_csc, q, self._a_con, lo, hi, verbose=False, polishing=False,
                               eps_abs=1e-7, eps_rel=1e-7, max_iter=4000, warm_starting=True)
        else:
            self._solver.update(Px=p_csc.data, q=q, l=lo, u=hi)
        res = self._solver.solve(raise_error=False)
        self.last_status = str(res.info.status)
        if res.x is None or not np.all(np.isfinite(res.x)):
            return self.last_forces[0] if self.last_forces.size else np.zeros((4, 3))  # keep last
        self.last_forces = res.x.reshape(self.cfg.horizon, 4, 3)
        forces: FloatArray = self.last_forces[0].copy()
        return forces