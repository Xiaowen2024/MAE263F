"""Elastic energies of the DER: stretching, bending, twisting (JAX).

Replaces homework_3's getFs / getFb / getFt and the hand-derived gradients and
Hessians in appendix/. Each energy is written once as a scalar function of one
element's local DOFs; forces and Jacobians come from jax.grad / jax.hessian,
vmapped over elements and scatter-added into the global arrays.

Energies (linear elastic, same as homework 3):
    E_s = 1/2 EA  eps^2           * ref_len          (per edge)
    E_b = 1/2 EI_i (kappa_i - kappa_bar_i)^2 / l_k   (per interior node, i = 1, 2)
          + 1/4 EI_nl |kappa - kappa_bar|^4 / l_k^3    (optional hardening term)
    E_t = 1/2 GJ  (tau - tau_bar)^2 / l_k            (per interior node)
kappa and tau are integrated quantities (as in the course notes).

A learned correction (hybrid model, see learned.py) can be added through `corr`;
it is None for the physics-only models.

The quartic bending term is off by default (EI_nl = 0). With curvature per unit
length k = |kappa - kappa_bar| / l_k it gives the bending moment
M = EI k (1 + (EI_nl / EI) k^2): a stiffening cable whose deviation from the
quadratic model is controlled. It is used to build the "model-mismatch"
reference that the quadratic baseline cannot represent exactly.

Sign convention (as homework 3): F = -dE/dq, J = dF/dq = -d2E/dq2.

Difference from homework 3's interface: bending and twisting take the PREVIOUS
converged frame (a1_prev, q_prev) instead of m1, m2 / refTwist at q. The
reference frame at q is recomputed inside the energy by time-parallel
transport, so the frame's dependence on q is part of the energy and autodiff
differentiates through it. At q = q_prev the forces equal homework 3's.

All arrays for bend/twist (kappa_bar, twist_bar, voronoi_len, ref_twist) are
per INTERIOR node, shape (nv-2, ...). Use geometry.voronoi_lengths(ref_len)[1:-1].
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import frame_util as fu
from . import learned
from .geometry import n_vertices, node_dofs


# ---------------------------------------------------------------------------
# Stencils (static index arrays)
# ---------------------------------------------------------------------------

def stretch_stencil(nv: int) -> np.ndarray:
    """DOFs of each edge [x_e, x_{e+1}], shape (ne, 6)."""
    e = np.arange(nv - 1)
    return np.concatenate([node_dofs(e), node_dofs(e + 1)], axis=1)


def bend_twist_stencil(nv: int) -> np.ndarray:
    """DOFs of each interior node k [x_{k-1}, th^{k-1}, x_k, th^k, x_{k+1}], shape (nv-2, 11)."""
    k = np.arange(1, nv - 1)
    return 4 * (k - 1)[:, None] + np.arange(11)


# ---------------------------------------------------------------------------
# Local strains
# ---------------------------------------------------------------------------

def stretch_strain(x6, ref_len):
    """Axial strain of one edge from its 6 DOFs."""
    return jnp.linalg.norm(x6[3:6] - x6[0:3]) / ref_len - 1.0


def bend_twist_strains(x11, a1_prev, t_prev, ref_twist_guess):
    """Integrated curvature (kappa1, kappa2) and twist tau at one interior node.

    x11:              local DOFs [x_{k-1}, th^e, x_k, th^f, x_{k+1}]
    a1_prev, t_prev:  (2, 3) reference director a1 and tangent of edges e, f at
                      the previous converged step
    ref_twist_guess:  reference twist at the previous step (for unwrapping)

    tau excludes the natural twist; it is theta^f - theta^e + reference twist.
    """
    x0, th_e, x1, th_f, x2 = x11[0:3], x11[3], x11[4:7], x11[7], x11[8:11]
    te = fu._normalize(x1 - x0)
    tf = fu._normalize(x2 - x1)

    a1e, a2e = fu.time_parallel_frame_from_tangents(a1_prev[0], t_prev[0], te)
    a1f, a2f = fu.time_parallel_frame_from_tangents(a1_prev[1], t_prev[1], tf)
    m1e, m2e = fu.material_frame(a1e, a2e, th_e)
    m1f, m2f = fu.material_frame(a1f, a2f, th_f)

    kappa = fu.curvature_pair(fu.curvature_binormal_pair(te, tf), m1e, m2e, m1f, m2f)
    tau = th_f - th_e + fu.reference_twist_pair(a1e, a1f, te, tf, ref_twist_guess)
    return kappa, tau


# ---------------------------------------------------------------------------
# Local energies
# ---------------------------------------------------------------------------

def stretch_energy_local(x6, ref_len, EA):
    eps = stretch_strain(x6, ref_len)
    return 0.5 * EA * eps**2 * ref_len


def bend_energy_local(x11, a1_prev, t_prev, ref_twist_guess, kappa_bar, voronoi_len, EI1, EI2,
                      EI_nl=0.0):
    kappa, _ = bend_twist_strains(x11, a1_prev, t_prev, ref_twist_guess)
    dk = kappa - kappa_bar
    dk2 = dk[0] ** 2 + dk[1] ** 2
    return (0.5 * (EI1 * dk[0] ** 2 + EI2 * dk[1] ** 2) / voronoi_len
            + 0.25 * EI_nl * dk2**2 / voronoi_len**3)


def twist_energy_local(x11, a1_prev, t_prev, ref_twist_guess, twist_bar, voronoi_len, GJ):
    _, tau = bend_twist_strains(x11, a1_prev, t_prev, ref_twist_guess)
    return 0.5 * GJ * (tau - twist_bar) ** 2 / voronoi_len


def correction_energy_local(x11, a1_prev, t_prev, ref_twist_guess, kappa_bar, twist_bar,
                            voronoi_len, corr):
    """Learned correction l_k * phi_w(khat, tauhat) at one interior node (see learned)."""
    kappa, tau = bend_twist_strains(x11, a1_prev, t_prev, ref_twist_guess)
    khat = (kappa - kappa_bar) / voronoi_len
    tauhat = (tau - twist_bar) / voronoi_len
    return voronoi_len * learned.density(corr, khat, tauhat)


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def _assemble(local_energy, q, dofs, elem_args, shared_args):
    """Sum local energies; return (E, F, J). elem_args are batched over elements,
    shared_args (stiffnesses) are broadcast."""
    x = q[dofs]

    def e(xl, *ea):
        return local_energy(xl, *ea, *shared_args)

    axes = (0,) * (1 + len(elem_args))
    E = jnp.sum(jax.vmap(e, in_axes=axes)(x, *elem_args))
    g = jax.vmap(jax.grad(e), in_axes=axes)(x, *elem_args)
    H = jax.vmap(jax.hessian(e), in_axes=axes)(x, *elem_args)

    n = q.shape[0]
    F = jnp.zeros(n, dtype=q.dtype).at[dofs].add(-g)
    J = jnp.zeros((n, n), dtype=q.dtype).at[dofs[:, :, None], dofs[:, None, :]].add(-H)
    return E, F, J


def _prev_edge_data(a1_prev, q_prev):
    """Previous-step a1 and tangent for the two edges of every interior node, (nv-2, 2, 3)."""
    t_prev = fu.tangents(q_prev)
    return (jnp.stack([a1_prev[:-1], a1_prev[1:]], axis=1),
            jnp.stack([t_prev[:-1], t_prev[1:]], axis=1))


def stretch_forces(q, ref_len, EA):
    """Stretching force and Jacobian (replaces getFs)."""
    dofs = stretch_stencil(n_vertices(q.shape[0]))
    _, F, J = _assemble(stretch_energy_local, q, dofs, (ref_len,), (EA,))
    return F, J


def bend_forces(q, a1_prev, q_prev, ref_twist_prev, kappa_bar, voronoi_len, EI1, EI2=None,
                EI_nl=0.0):
    """Bending force and Jacobian (replaces getFb)."""
    EI2 = EI1 if EI2 is None else EI2
    dofs = bend_twist_stencil(n_vertices(q.shape[0]))
    a1p, tp = _prev_edge_data(a1_prev, q_prev)
    _, F, J = _assemble(bend_energy_local, q, dofs,
                        (a1p, tp, ref_twist_prev, kappa_bar, voronoi_len), (EI1, EI2, EI_nl))
    return F, J


def twist_forces(q, a1_prev, q_prev, ref_twist_prev, twist_bar, voronoi_len, GJ):
    """Twisting force and Jacobian (replaces getFt)."""
    dofs = bend_twist_stencil(n_vertices(q.shape[0]))
    a1p, tp = _prev_edge_data(a1_prev, q_prev)
    _, F, J = _assemble(twist_energy_local, q, dofs,
                        (a1p, tp, ref_twist_prev, twist_bar, voronoi_len), (GJ,))
    return F, J


def correction_forces(q, a1_prev, q_prev, ref_twist_prev, kappa_bar, twist_bar, voronoi_len,
                      corr):
    """Force and Jacobian of the learned correction (hybrid model)."""
    dofs = bend_twist_stencil(n_vertices(q.shape[0]))
    a1p, tp = _prev_edge_data(a1_prev, q_prev)
    _, F, J = _assemble(correction_energy_local, q, dofs,
                        (a1p, tp, ref_twist_prev, kappa_bar, twist_bar, voronoi_len), (corr,))
    return F, J


def elastic_energy(q, a1_prev, q_prev, ref_twist_prev, ref_len, kappa_bar, twist_bar,
                   voronoi_len, EA, EI1, GJ, EI2=None, EI_nl=0.0, corr=None):
    """Total elastic energy (scalar), e.g. for jax.grad with respect to stiffnesses."""
    EI2 = EI1 if EI2 is None else EI2
    nv = n_vertices(q.shape[0])
    a1p, tp = _prev_edge_data(a1_prev, q_prev)
    xs = q[stretch_stencil(nv)]
    xb = q[bend_twist_stencil(nv)]
    Es = jax.vmap(stretch_energy_local, in_axes=(0, 0, None))(xs, ref_len, EA)
    Eb = jax.vmap(bend_energy_local, in_axes=(0, 0, 0, 0, 0, 0, None, None, None))(
        xb, a1p, tp, ref_twist_prev, kappa_bar, voronoi_len, EI1, EI2, EI_nl)
    Et = jax.vmap(twist_energy_local, in_axes=(0, 0, 0, 0, 0, 0, None))(
        xb, a1p, tp, ref_twist_prev, twist_bar, voronoi_len, GJ)
    E = jnp.sum(Es) + jnp.sum(Eb) + jnp.sum(Et)
    if corr is not None:
        Ec = jax.vmap(correction_energy_local, in_axes=(0, 0, 0, 0, 0, 0, 0, None))(
            xb, a1p, tp, ref_twist_prev, kappa_bar, twist_bar, voronoi_len, corr)
        E = E + jnp.sum(Ec)
    return E
