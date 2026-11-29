"""The benchmark scene: a cable clamped at one end, its other end held by a gripper.

The cable starts straight along +x. A settling phase moves the gripper inward to
`start_span` so the cable sags into a loop under gravity, then waits (with extra
damping) until it is at rest. Tasks start from that rest state.

Gripper translations are cubic B-splines with K control points (offsets from
the start pose, first control point pinned at zero so every motion starts at
rest); the gripper rotation is a prescribed rotation-vector schedule.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import BSpline

from . import geometry as geo
from .boundary import make_setup
from .rod import RodParams, RodState, make_rod
from .sim import rollout
from .stepper import SolverOptions


@dataclass(frozen=True)
class CableConfig:
    nv: int = 21
    length: float = 0.5          # m
    radius: float = 2.0e-3       # m
    E: float = 1.0e7             # Pa
    nu: float = 0.5
    rho: float = 1200.0          # kg/m^3
    damping: float = 2.0         # 1/s
    EI_nl: float = 0.0           # N m^4, quartic bending (mismatch reference)
    dt: float = 0.01             # s
    start_span: float = 0.6      # gripper x at task start, as a fraction of length
    settle_move: float = 1.0     # s, gripper moves inward
    settle_hold: float = 2.0     # s, hold with extra damping
    settle_damping: float = 20.0  # 1/s


def make(cfg: CableConfig, **overrides):
    """Rod parameters and the straight initial state. overrides replace RodParams fields."""
    nodes = geo.straight_nodes(cfg.nv, cfg.length)
    rod, s0 = make_rod(nodes, cfg.E, cfg.nu, cfg.rho, cfg.radius, damping=cfg.damping,
                       EI_nl=cfg.EI_nl)
    rod = rod._replace(**overrides)
    s0 = s0._replace(t=jnp.asarray(0.0))
    return rod, s0


def options(cfg: CableConfig, tol=1e-10):
    return SolverOptions(dt=cfg.dt, tol=tol, max_iter=40)


def smoothstep(s):
    s = np.clip(s, 0.0, 1.0)
    return s**3 * (10 - 15 * s + 6 * s**2)


def settle(cfg: CableConfig, rod: RodParams, s0: RodState):
    """Bring the gripper to the start pose and let the cable come to rest."""
    setup = make_setup(s0)
    p0 = np.asarray(setup.ref.p0)
    p1 = p0.copy()
    p1[0] = cfg.start_span * cfg.length
    n_move = int(round(cfg.settle_move / cfg.dt))
    n_hold = int(round(cfg.settle_hold / cfg.dt))
    a = smoothstep(np.arange(1, n_move + 1) / n_move)
    P = np.concatenate([p0 + a[:, None] * (p1 - p0), np.repeat(p1[None], n_hold, 0)])
    Rv = np.zeros_like(P)
    rod_settle = rod._replace(damping=cfg.settle_damping)
    final, _ = jax.jit(lambda s: rollout(s, rod_settle, P, Rv, setup, options(cfg)))(s0)
    return final._replace(u=jnp.zeros_like(final.u), t=jnp.asarray(0.0)), setup


def bspline_basis(n_steps: int, n_ctrl: int, degree: int = 3) -> np.ndarray:
    """(n_steps, n_ctrl) clamped B-spline basis evaluated at t_k = k / n_steps, k = 1..n_steps."""
    n_knots_inner = n_ctrl - degree - 1
    inner = np.linspace(0, 1, n_knots_inner + 2)[1:-1]
    knots = np.concatenate([np.zeros(degree + 1), inner, np.ones(degree + 1)])
    s = np.arange(1, n_steps + 1) / n_steps
    B = np.zeros((n_steps, n_ctrl))
    for j in range(n_ctrl):
        c = np.zeros(n_ctrl)
        c[j] = 1.0
        B[:, j] = BSpline(knots, c, degree, extrapolate=False)(np.minimum(s, 1 - 1e-12))
    return B


def commands(p_start, B, ctrl, rot_ctrl=None):
    """Gripper positions (T,3) and rotation vectors (T,3) from spline control offsets.

    ctrl: (K-1, 3) free control points (the first one is pinned at zero).
    rot_ctrl: optional (K-1, 3) rotation-vector control points (same basis)."""
    full = jnp.concatenate([jnp.zeros((1, 3)), ctrl], axis=0)
    P = p_start + B @ full
    if rot_ctrl is None:
        Rv = jnp.zeros_like(P)
    else:
        Rv = B @ jnp.concatenate([jnp.zeros((1, 3)), rot_ctrl], axis=0)
    return P, Rv
