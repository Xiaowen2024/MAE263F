"""Implicit-Euler time stepping with Newton's method, differentiable by the adjoint.

One step solves, for the free DOFs q_f of the new configuration q,

    f(q) = M/dt * ((q - q_n)/dt - u_n) + c M (q - q_n)/dt - F_el(q) - F_g = 0     (1)

with the constrained DOFs q_c set to the boundary values. F_el = -dE/dq uses the
reference frame time-parallel transported from the previous step, so it is
exactly homework 3's force (see elastics). The Newton Jacobian is
A = df_f/dq_f = M/dt^2 (1 + c dt) - d2E/dq_f^2, assembled from local Hessians.

Gradients. The Newton loop itself is never differentiated. `solve_step` has a
custom VJP based on the implicit function theorem: at the converged root,
f_f(q_f*(p), p) = 0, so for any upstream gradient qbar,

    lambda = A^{-T} qbar_f,        pbar = -lambda^T df_f/dp,

where p collects the previous state, the rod parameters and the boundary values.
df_f/dp is obtained with jax.vjp of the residual, so any differentiable change to
the energy (e.g. a learned correction) gets correct gradients for free.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import frame_util as fu
from .elastics import (bend_forces, correction_forces, elastic_energy, stretch_forces,
                       twist_forces)
from .rod import RodParams, RodState


class SolverOptions(NamedTuple):
    dt: float
    tol: float = 1e-10       # max-norm of the free residual [N]
    max_iter: int = 30


# ---------------------------------------------------------------------------
# 1. Residual of implicit Euler
# ---------------------------------------------------------------------------

def internal_forces(q, prev: RodState, rod: RodParams):
    """Elastic + gravity force at q (frames transported from prev)."""
    def energy(q_):
        return elastic_energy(q_, prev.a1, prev.q, prev.ref_twist, rod.ref_len, rod.kappa_bar,
                              rod.twist_bar, rod.voronoi_len, rod.EA, rod.EI, rod.GJ,
                              EI_nl=rod.EI_nl, corr=rod.corr)
    return -jax.grad(energy)(q) + rod.Fg


def residual(q, prev: RodState, rod: RodParams, dt):
    """f(q) of eq. (1), full length (fixed entries are reaction forces)."""
    v = (q - prev.q) / dt
    return rod.mass / dt * (v - prev.u) + rod.damping * rod.mass * v - internal_forces(q, prev, rod)


def residual_and_jacobian(q, prev: RodState, rod: RodParams, dt):
    """f(q) and df/dq, with the elastic Hessian assembled element by element."""
    Fs, Js = stretch_forces(q, rod.ref_len, rod.EA)
    Fb, Jb = bend_forces(q, prev.a1, prev.q, prev.ref_twist, rod.kappa_bar, rod.voronoi_len,
                         rod.EI, EI_nl=rod.EI_nl)
    Ft, Jt = twist_forces(q, prev.a1, prev.q, prev.ref_twist, rod.twist_bar, rod.voronoi_len,
                          rod.GJ)
    if rod.corr is not None:
        Fc, Jc = correction_forces(q, prev.a1, prev.q, prev.ref_twist, rod.kappa_bar,
                                   rod.twist_bar, rod.voronoi_len, rod.corr)
        Fb, Jb = Fb + Fc, Jb + Jc
    v = (q - prev.q) / dt
    f = (rod.mass / dt * (v - prev.u) + rod.damping * rod.mass * v
         - (Fs + Fb + Ft + rod.Fg))
    dfdq = jnp.diag(rod.mass * (1.0 / dt**2 + rod.damping / dt)) - (Js + Jb + Jt)
    return f, dfdq


# ---------------------------------------------------------------------------
# 2. Generic Newton on the free DOFs
# ---------------------------------------------------------------------------

def newton(fun_and_jac, q_init, free, tol, max_iter, potential=None):
    """Solve fun(q)[free] = 0 for q[free]; the other entries of q stay fixed.

    Knows nothing about rods. If `potential` is given, fun must be its gradient
    and Newton is safeguarded as a minimizer of it: an indefinite Jacobian is
    shifted to be positive definite, and the step is halved until the potential
    decreases (Armijo). Near the root this is plain Newton (full steps, no shift).
    Returns (q, converged, n_iter, final residual norm).
    """
    def direction(f, J):
        A = J[jnp.ix_(free, free)]
        g = f[free]
        if potential is None:
            return jnp.linalg.solve(A, g), g
        A = 0.5 * (A + A.T)
        lam_min = jnp.linalg.eigvalsh(A)[0]
        scale = jnp.max(jnp.abs(jnp.diag(A)))
        # shift only if (numerically) indefinite: the twist DOFs are legitimately
        # ~1e-8 times softer than stretching, so no scale-relative threshold here
        shift = jnp.where(lam_min > 1e-14 * scale, 0.0, 1e-10 * scale - 1.01 * lam_min)
        return jnp.linalg.solve(A + shift * jnp.eye(A.shape[0]), g), g

    def line_search(q, dq, g):
        if potential is None:
            return q.at[free].add(-dq)
        phi0 = potential(q)
        slope = jnp.dot(g, dq)                     # > 0: -dq is a descent direction
        slack = 1e-13 * (jnp.abs(phi0) + 1.0)      # round-off allowance near the root

        def cond(c):
            a, phi = c
            return (phi > phi0 - 1e-4 * a * slope + slack) & (a > 1e-6)

        def body(c):
            a, _ = c
            a = 0.5 * a
            return a, potential(q.at[free].add(-a * dq))

        a, _ = jax.lax.while_loop(cond, body, (1.0, potential(q.at[free].add(-dq))))
        return q.at[free].add(-a * dq)

    def cond(c):
        _, it, err = c
        return (err > tol) & (it < max_iter)

    def body(c):
        q, it, _ = c
        f, J = fun_and_jac(q)
        dq, g = direction(f, J)
        q = line_search(q, dq, g)
        return q, it + 1, jnp.max(jnp.abs(f[free]))

    q, it, _ = jax.lax.while_loop(cond, body, (q_init, 0, jnp.inf))
    err = jnp.max(jnp.abs(fun_and_jac(q)[0][free]))
    return q, err <= tol, it, err


def incremental_potential(q, prev: RodState, rod: RodParams, dt):
    """Phi(q) whose gradient is the residual (1): inertia + damping + elastic - gravity."""
    dqn = q - prev.q
    pred = dqn - dt * prev.u
    inertia = 0.5 * jnp.sum(rod.mass * pred**2) / dt**2
    damp = 0.5 * rod.damping * jnp.sum(rod.mass * dqn**2) / dt
    E = elastic_energy(q, prev.a1, prev.q, prev.ref_twist, rod.ref_len, rod.kappa_bar,
                       rod.twist_bar, rod.voronoi_len, rod.EA, rod.EI, rod.GJ, EI_nl=rod.EI_nl,
                       corr=rod.corr)
    return inertia + damp + E - jnp.dot(rod.Fg, q)


# ---------------------------------------------------------------------------
# 3. One step: boundary values -> Newton -> (q*), differentiable by the adjoint
# ---------------------------------------------------------------------------

@partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def solve_step(prev: RodState, rod: RodParams, bc_values, bc: "Constraints", opt: SolverOptions):
    """New configuration q* with q*[bc.fixed] = bc_values and f(q*)[bc.free] = 0.

    If Newton does not converge, q* is NaN: a non-converged state is not a root,
    so the adjoint would return a wrong gradient. Optimizers treat a NaN loss as
    a rejected probe."""
    q, ok, _, _ = _solve(prev, rod, bc_values, bc, opt)
    return jnp.where(ok, q, jnp.nan)


def _solve(prev, rod, bc_values, bc, opt):
    fixed, free = np.asarray(bc.fixed), np.asarray(bc.free)
    q0 = prev.q + opt.dt * prev.u              # explicit predictor
    q0 = q0.at[fixed].set(bc_values)
    return newton(lambda q: residual_and_jacobian(q, prev, rod, opt.dt),
                  q0, free, opt.tol, opt.max_iter,
                  potential=lambda q: incremental_potential(q, prev, rod, opt.dt))


def _solve_fwd(prev, rod, bc_values, bc, opt):
    q = solve_step(prev, rod, bc_values, bc, opt)
    return q, (q, prev, rod, bc_values)


def _solve_bwd(bc, opt, res, qbar):
    q, prev, rod, bc_values = res
    fixed, free = np.asarray(bc.fixed), np.asarray(bc.free)

    def f_free(prev_, rod_, vals_):
        return residual(q.at[fixed].set(vals_), prev_, rod_, opt.dt)[free]

    _, J = residual_and_jacobian(q, prev, rod, opt.dt)
    A = J[jnp.ix_(free, free)]
    lam = jnp.linalg.solve(A.T, qbar[free])
    _, vjp = jax.vjp(f_free, prev, rod, bc_values)
    prev_bar, rod_bar, vals_bar = vjp(-lam)
    vals_bar = vals_bar + qbar[fixed]          # q*[fixed] = bc_values directly
    return prev_bar, rod_bar, vals_bar


solve_step.defvjp(_solve_fwd, _solve_bwd)


class Constraints(NamedTuple):
    """Static index sets: constrained DOFs and free DOFs (NumPy int arrays as tuples
    so the object is hashable and can be a static argument)."""
    fixed: tuple
    free: tuple

    @staticmethod
    def from_fixed(fixed, ndof):
        fixed = np.unique(np.asarray(fixed, dtype=int))
        free = np.setdiff1d(np.arange(ndof), fixed)
        return Constraints(tuple(int(i) for i in fixed), tuple(int(i) for i in free))


def step(prev: RodState, rod: RodParams, bc_values, bc: Constraints, opt: SolverOptions) -> RodState:
    """One implicit-Euler step with prescribed values on the constrained DOFs."""
    q = solve_step(prev, rod, bc_values, bc, opt)
    a1, _ = fu.time_parallel_frame(prev.a1, prev.q, q)
    ref_twist = fu.reference_twist(a1, fu.tangents(q), prev.ref_twist)
    return RodState(q=q, u=(q - prev.q) / opt.dt, a1=a1, ref_twist=ref_twist, t=prev.t + opt.dt)


def step_with_info(prev, rod, bc_values, bc, opt):
    """Same as `step` but also returns (converged, n_iter, residual); not differentiable."""
    q, ok, it, err = _solve(prev, rod, bc_values, bc, opt)
    a1, _ = fu.time_parallel_frame(prev.a1, prev.q, q)
    ref_twist = fu.reference_twist(a1, fu.tangents(q), prev.ref_twist)
    new = RodState(q=q, u=(q - prev.q) / opt.dt, a1=a1, ref_twist=ref_twist, t=prev.t + opt.dt)
    return new, (ok, it, err)
