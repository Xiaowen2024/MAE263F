"""Boundary conditions: a clamped start and a driven gripper at the end.

Clamp: nodes 0, 1 and the twist angle of edge 0 keep their initial values.

Gripper: holds the last edge. Its pose is (p, R), with p the position of the last
node and R a rotation relative to the gripper's reference pose. With t0 and m1_0
the last edge's tangent and first material director in that reference pose, the
gripper prescribes

    x_{N-1} = p,   x_{N-2} = p - l t,   t = R t0,
    theta^{N-2} such that the material director m1 of the last edge equals R m1_0.

theta is measured from the time-parallel reference director a1 (which depends
only on the prescribed tangent), and is unwrapped near its previous value.
Everything is differentiable in (p, R), so gradients reach the gripper commands.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import frame_util as fu
from .geometry import positions
from .rod import RodState
from .stepper import Constraints


def clamp_dofs(nv):
    return np.arange(0, 7)


def gripper_dofs(nv):
    return np.arange(4 * (nv - 2), 4 * nv - 1)


class GripperRef(NamedTuple):
    t0: jnp.ndarray       # (3,) last-edge tangent in the reference pose
    m1_0: jnp.ndarray     # (3,) last-edge material director in the reference pose
    length: float         # last-edge length
    p0: jnp.ndarray       # (3,) last-node position in the reference pose


def gripper_reference(state: RodState) -> GripperRef:
    q = state.q
    x = positions(q)
    t = fu._normalize(x[-1] - x[-2])
    a2 = jnp.cross(t, state.a1[-1])
    m1, _ = fu.material_frame(state.a1[-1], a2, q[-4])
    return GripperRef(t0=t, m1_0=m1, length=jnp.linalg.norm(x[-1] - x[-2]), p0=x[-1])


def rotvec_to_matrix(r):
    """Rodrigues formula, smooth at r = 0."""
    th2 = jnp.dot(r, r)
    th = jnp.sqrt(th2 + 1e-30)
    K = jnp.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])
    small = th2 < 1e-12
    a = jnp.where(small, 1.0 - th2 / 6.0, jnp.sin(th) / th)
    b = jnp.where(small, 0.5 - th2 / 24.0, (1.0 - jnp.cos(th)) / th2)
    return jnp.eye(3) + a * K + b * (K @ K)


def gripper_values(prev: RodState, ref: GripperRef, p, R):
    """Prescribed [x_{N-2}, theta^{N-2}, x_{N-1}] for gripper pose (p, R)."""
    t = R @ ref.t0
    m1_target = R @ ref.m1_0
    x_end = p
    x_pre = p - ref.length * t
    t_prev = fu.tangents(prev.q)[-1]
    a1, _ = fu.time_parallel_frame_from_tangents(prev.a1[-1], t_prev, t)
    th_prev = prev.q[-4]
    d = fu.signed_angle(a1, m1_target, t) - th_prev
    th = th_prev + jnp.arctan2(jnp.sin(d), jnp.cos(d))
    return jnp.concatenate([x_pre, th[None], x_end])


class Setup(NamedTuple):
    """Static description of the clamped-gripper problem."""
    bc: Constraints
    clamp_values: jnp.ndarray
    ref: GripperRef


def make_setup(state0: RodState) -> Setup:
    ndof = state0.q.shape[0]
    nv = (ndof + 1) // 4
    fixed = np.concatenate([clamp_dofs(nv), gripper_dofs(nv)])
    return Setup(bc=Constraints.from_fixed(fixed, ndof),
                 clamp_values=state0.q[clamp_dofs(nv)],
                 ref=gripper_reference(state0))


def bc_values(setup: Setup, prev: RodState, p, R):
    return jnp.concatenate([setup.clamp_values, gripper_values(prev, setup.ref, p, R)])
