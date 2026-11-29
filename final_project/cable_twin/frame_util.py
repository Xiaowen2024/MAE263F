"""Frame utilities: tangents, parallel transport, reference/material frames,
reference twist and discrete curvature.

Refactored from homework_3/der_functions.py into JAX:
- Vectorized over edges / nodes, no Python loops.
- Branch-free formulas (no `if norm == 0`, no sign `if`), so everything is
  differentiable and works under jit / grad / vmap.
- Pure functions: inputs are never modified in place.

Vector arguments may carry leading batch dimensions: shape (..., 3).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .geometry import positions


# ---------------------------------------------------------------------------
# Small vector helpers
# ---------------------------------------------------------------------------

def _dot(a, b):
    return jnp.sum(a * b, axis=-1)


def _normalize(v):
    return v / jnp.linalg.norm(v, axis=-1, keepdims=True)


def signed_angle(u, v, n):
    """Signed angle from u to v about axis n (right-hand rule), in (-pi, pi]."""
    w = jnp.cross(u, v)
    return jnp.arctan2(_dot(w, _normalize(n)), _dot(u, v))


def rotate_axis_angle(v, axis, angle):
    """Rotate v about unit `axis` by `angle` (Rodrigues)."""
    c = jnp.cos(angle)[..., None]
    s = jnp.sin(angle)[..., None]
    return c * v + s * jnp.cross(axis, v) + _dot(axis, v)[..., None] * (1.0 - c) * axis


def parallel_transport(u, t1, t2):
    """Transport u from unit tangent t1 to unit tangent t2 by the minimal rotation.

    P(u) = (t1.t2) u + (t1 x t2) x u + ((t1 x t2).u / (1 + t1.t2)) (t1 x t2)

    Smooth everywhere except t1 = -t2; equals u when t1 = t2.
    """
    b = jnp.cross(t1, t2)
    c = _dot(t1, t2)[..., None]
    return c * u + jnp.cross(b, u) + (_dot(b, u)[..., None] / (1.0 + c)) * b


def project_to_normal(d, t):
    """Remove the component of d along unit t and renormalize (re-orthogonalization)."""
    return _normalize(d - _dot(d, t)[..., None] * t)


# ---------------------------------------------------------------------------
# Tangents and frames
# ---------------------------------------------------------------------------

def tangents(q):
    """Unit tangent of each edge, shape (ne, 3)."""
    return _normalize(jnp.diff(positions(q), axis=0))


def orthonormal_adapted_frame(t):
    """Any (d1, d2) with d1 perpendicular to t and d2 = t x d1 (deterministic).

    Same choice as homework 3: d1 = t x [0, 0, -1], or t x [0, 1, 0] if t is vertical.
    """
    d1 = jnp.cross(t, jnp.array([0.0, 0.0, -1.0]))
    alt = jnp.cross(t, jnp.array([0.0, 1.0, 0.0]))
    d1 = jnp.where(jnp.linalg.norm(d1, axis=-1, keepdims=True) < 1e-6, alt, d1)
    d1 = _normalize(d1)
    return d1, jnp.cross(t, d1)


def space_parallel_frame(q, a1_first=None):
    """Reference frame at t = 0: transport a1 of the first edge along the rod."""
    t = tangents(q)
    if a1_first is None:
        a1_first, _ = orthonormal_adapted_frame(t[0])

    def body(a1_prev, ts):
        t_prev, t_next = ts
        a1 = project_to_normal(parallel_transport(a1_prev, t_prev, t_next), t_next)
        return a1, a1

    _, rest = jax.lax.scan(body, a1_first, (t[:-1], t[1:]))
    a1 = jnp.concatenate([a1_first[None, :], rest], axis=0)
    return a1, jnp.cross(t, a1)


def time_parallel_frame(a1_old, q_old, q_new):
    """Reference frame at the new configuration: transport each edge's a1 in time
    from its old tangent to its new tangent."""
    return time_parallel_frame_from_tangents(a1_old, tangents(q_old), tangents(q_new))


def time_parallel_frame_from_tangents(a1_old, t_old, t_new):
    a1 = project_to_normal(parallel_transport(a1_old, t_old, t_new), t_new)
    return a1, jnp.cross(t_new, a1)


def material_frame(a1, a2, theta):
    """Material directors m1, m2 of each edge: reference frame rotated by theta."""
    c = jnp.cos(theta)[..., None]
    s = jnp.sin(theta)[..., None]
    return c * a1 + s * a2, -s * a1 + c * a2


def reference_twist(a1, t, ref_twist_guess):
    """Reference twist at each interior node k = 1 .. nv-2, shape (nv-2,).

    Angle between a1 of edge k-1 (parallel transported to edge k) and a1 of
    edge k, unwrapped near `ref_twist_guess` so it never jumps by 2*pi.
    """
    return reference_twist_pair(a1[:-1], a1[1:], t[:-1], t[1:], ref_twist_guess)


def reference_twist_pair(a1e, a1f, te, tf, guess):
    """Reference twist between consecutive edges e -> f (batched)."""
    ut = rotate_axis_angle(parallel_transport(a1e, te, tf), tf, guess)
    return guess + signed_angle(ut, a1f, tf)


# ---------------------------------------------------------------------------
# Curvature
# ---------------------------------------------------------------------------

def curvature_binormal_pair(te, tf):
    """Discrete curvature binormal (kappa b) between edges e -> f (batched)."""
    return 2.0 * jnp.cross(te, tf) / (1.0 + _dot(te, tf))[..., None]


def curvature_binormal(t):
    """Discrete curvature binormal (kappa b)_k at interior nodes, shape (nv-2, 3)."""
    return curvature_binormal_pair(t[:-1], t[1:])


def curvature_pair(kb, m1e, m2e, m1f, m2f):
    """Integrated material curvature (kappa1, kappa2) from (kappa b) and the two
    edges' material directors (batched). Sign convention of appendix/computekappa.py."""
    k1 = 0.5 * _dot(kb, m2e + m2f)
    k2 = -0.5 * _dot(kb, m1e + m1f)
    return jnp.stack([k1, k2], axis=-1)


def curvature(q, m1, m2):
    """Integrated material curvature (kappa1, kappa2) at interior nodes, shape (nv-2, 2).

    Divide by the Voronoi length to get curvature per unit length.
    """
    kb = curvature_binormal(tangents(q))
    return curvature_pair(kb, m1[:-1], m2[:-1], m1[1:], m2[1:])
