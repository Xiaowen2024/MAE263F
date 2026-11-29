"""Rollouts of the clamped-gripper cable (lax.scan over implicit-Euler steps).

`rollout` is differentiable with respect to the initial state, the rod
parameters and the gripper commands (adjoint of each step, chained by reverse-
mode through the scan).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .boundary import Setup, bc_values, rotvec_to_matrix
from .rod import RodParams, RodState
from .stepper import SolverOptions, step, step_with_info


def rollout(state0: RodState, rod: RodParams, positions, rotvecs, setup: Setup,
            opt: SolverOptions):
    """Gripper positions (T, 3) and rotation vectors (T, 3) -> trajectory of q (T, ndof)."""
    def body(s, cmd):
        p, r = cmd
        s = step(s, rod, bc_values(setup, s, p, rotvec_to_matrix(r)), setup.bc, opt)
        return s, s.q

    final, qs = jax.lax.scan(body, state0, (positions, rotvecs))
    return final, qs


def rollout_with_info(state0, rod, positions, rotvecs, setup, opt):
    """As `rollout` but also returns per-step (converged, n_iter, residual)."""
    def body(s, cmd):
        p, r = cmd
        s, info = step_with_info(s, rod, bc_values(setup, s, p, rotvec_to_matrix(r)), setup.bc, opt)
        return s, (s.q, info)

    final, (qs, info) = jax.lax.scan(body, state0, (positions, rotvecs))
    return final, qs, info


def node_positions(qs, nodes):
    """Positions of selected nodes along a trajectory: (T, len(nodes), 3)."""
    idx = 4 * jnp.asarray(nodes)[:, None] + jnp.arange(3)
    return qs[..., idx]
