"""Learned energy correction for the hybrid model.

The hybrid adds one term to the DER energy, per interior node k,

    E_corr = sum_k  l_k * phi_w(khat_k, tauhat_k),

with khat = (kappa - kappa_bar) / l_k the curvature per unit length (2-vector),
tauhat = (tau - tau_bar) / l_k the twist per unit length, and l_k the Voronoi
length. phi_w is a small MLP of the isotropic invariants

    z = (|khat|^2 / K_S^2,  tauhat^2 / T_S^2),

with its value and its linear part at zero strain removed. Because it depends
on squared strains, its gradient at zero strain vanishes, so the correction
never moves the rest shape; because its linear part in z is removed, it does
not change the small-strain stiffness either, which stays EI and GJ (fitted
jointly). It only describes how the law departs from linear at larger strains.
Isotropy in the cross-section is the one modeling assumption built in.

The last layer starts at zero, so an untrained hybrid is exactly the baseline.
Being an energy, the term keeps the incremental potential, the symmetric
Jacobian and the adjoint of `stepper` intact: forces, Hessians and parameter
gradients all come from autodiff, with no new derivations.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

K_S = 20.0       # 1/m, curvature scale (resting loop: 15-23 1/m)
T_S = 10.0       # rad/m, twist-rate scale
E_SCALE = 0.05   # J/m, energy-density scale (~ EI K_S^2 for the benchmark cable)
Z0 = 4.0         # saturation of the removed linear part, in units of z (data: z <~ 1.2)


def init_mlp(seed=0, hidden=(16, 16), n_in=2, std=0.5):
    """Weights [(W, b), ...] of a tanh MLP with scalar output; last layer zero."""
    rng = np.random.default_rng(seed)
    sizes = (n_in,) + tuple(hidden)
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers.append((jnp.asarray(std * rng.standard_normal((a, b)) * np.sqrt(2.0 / a)),
                       jnp.asarray(0.1 * rng.standard_normal(b))))
    layers.append((jnp.zeros((sizes[-1], 1)), jnp.zeros(1)))
    return tuple(layers)


def mlp(w, z):
    h = z
    for W, b in w[:-1]:
        h = jnp.tanh(h @ W + b)
    W, b = w[-1]
    return (h @ W + b)[..., 0]


def density(w, khat, tauhat):
    """phi_w [J/m] at one node.

    phi_w = E_SCALE [g(z) - g(0) - grad g(0) . Z0 tanh(z / Z0)]: the network's
    value and its slope at z = 0 are removed. A term linear in z is exactly a
    quadratic energy, i.e. a change of EI or GJ; without this, (EI, GJ) and the
    network span the same directions and the joint fit crawls along a flat
    valley. With it, EI and GJ are the small-strain stiffnesses and phi_w is the
    nonlinear part of the law (phi_w = O(|khat|^4 + tauhat^4)). The slope is
    removed through Z0 tanh(z / Z0) (= z + O(z^3)) rather than z itself so that
    phi_w stays bounded: tanh saturates the network, and an unbounded -c z term
    could make the total energy unbounded below at large strain."""
    z = jnp.stack([jnp.dot(khat, khat) / K_S**2, tauhat**2 / T_S**2])
    g0, dg0 = jax.value_and_grad(lambda z0: mlp(w, z0))(jnp.zeros(2))
    return E_SCALE * (mlp(w, z) - g0 - jnp.dot(dg0, Z0 * jnp.tanh(z / Z0)))


def l2(w):
    return sum(jnp.sum(W**2) for W, _ in w)
