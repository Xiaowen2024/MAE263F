"""Rod (cable): the changing state and the fixed parameters.

Other shapes (e.g. a shell or a rod network) get their own module.

Both are NamedTuples, so JAX treats them as pytrees: they can be passed into
jit-compiled functions, and gradients can be taken with respect to any field
of RodParams (stiffnesses, natural curvature, ...).
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from . import frame_util, geometry


class RodState(NamedTuple):
    """Changes every time step; only what cannot be recomputed from q."""
    q: jnp.ndarray          # (4nv-1,) node positions + edge twist angles
    u: jnp.ndarray          # (4nv-1,) velocity
    a1: jnp.ndarray         # (ne, 3)  reference director (time-parallel transported)
    ref_twist: jnp.ndarray  # (nv-2,)  reference twist, kept to unwrap the 2*pi branch
    t: float                # current time [s]


class RodParams(NamedTuple):
    """Fixed for the whole simulation (but differentiable)."""
    ref_len: jnp.ndarray      # (ne,)      undeformed edge length
    voronoi_len: jnp.ndarray  # (nv-2,)    undeformed Voronoi length of interior nodes
    mass: jnp.ndarray         # (4nv-1,)   lumped mass per DOF
    kappa_bar: jnp.ndarray    # (nv-2, 2)  natural integrated curvature
    twist_bar: jnp.ndarray    # (nv-2,)    natural integrated twist
    Fg: jnp.ndarray           # (4nv-1,)   gravity force
    EA: float                 # stretching stiffness [N]
    EI: float                 # bending stiffness [N m^2]
    GJ: float                 # twisting stiffness [N m^2]
    damping: float = 0.0      # mass-proportional viscous damping c [1/s]: F_d = -c M u
    EI_nl: float = 0.0        # quartic bending coefficient [N m^4] (0 = linear elastic)
    corr: object = None       # learned-correction weights (hybrid model), see learned.py


def make_rod(nodes, E, nu, rho, r0, g=(0.0, 0.0, -9.81), mass_lengths=None,
             damping=0.0, EI_nl=0.0):
    """Build RodParams and the initial RodState from undeformed node positions.

    nodes:         (nv, 3) stress-free shape, e.g. geometry.arc_nodes(...)
    E, nu, rho, r0: Young's modulus [Pa], Poisson ratio, density [kg/m^3], radius [m]
    mass_lengths:  material length per edge used for the mass; defaults to the
                   edge (chord) lengths. Homework 3 uses the arc length L/ne,
                   so pass np.full(ne, L/ne) to reproduce it exactly.
    damping:       mass-proportional viscous damping coefficient [1/s]
    EI_nl:         quartic bending coefficient [N m^4], see elastics
    """
    nodes = np.asarray(nodes, dtype=float)
    nv = nodes.shape[0]
    q0 = geometry.pack(nodes)

    ref_len = geometry.edge_lengths(nodes)
    vor = geometry.voronoi_lengths(ref_len)
    mass = geometry.mass_vector(ref_len if mass_lengths is None else np.asarray(mass_lengths), rho, r0)

    pos = geometry.node_dofs(np.arange(nv))
    Fg = np.zeros_like(q0)
    Fg[pos] = mass[pos] * np.asarray(g, dtype=float)

    a1, a2 = frame_util.space_parallel_frame(q0)
    m1, m2 = frame_util.material_frame(a1, a2, q0[3::4])
    kappa_bar = frame_util.curvature(q0, m1, m2)

    G = E / (2.0 * (1.0 + nu))
    params = RodParams(
        ref_len=jnp.asarray(ref_len),
        voronoi_len=jnp.asarray(vor[1:-1]),
        mass=jnp.asarray(mass),
        kappa_bar=kappa_bar,
        twist_bar=jnp.zeros(nv - 2),
        Fg=jnp.asarray(Fg),
        EA=E * np.pi * r0**2,
        EI=E * np.pi * r0**4 / 4.0,
        GJ=G * np.pi * r0**4 / 2.0,
        damping=float(damping),
        EI_nl=float(EI_nl),
    )
    state0 = RodState(
        q=jnp.asarray(q0),
        u=jnp.zeros_like(jnp.asarray(q0)),
        a1=a1,
        ref_twist=jnp.zeros(nv - 2),
        t=0.0,
    )
    return params, state0
