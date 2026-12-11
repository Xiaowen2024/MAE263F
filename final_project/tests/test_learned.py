"""Learned energy correction (hybrid model): consistency with the solver and its adjoint."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

import cable_twin  # noqa: F401
from cable_twin import learned
from cable_twin import scenario as sc
from cable_twin import sim
from cable_twin import stepper as st


def small_scene():
    cfg = sc.CableConfig(nv=7, settle_move=0.2, settle_hold=0.2)
    rod, s0 = sc.make(cfg)
    s_init, setup = sc.settle(cfg, rod, s0)
    return cfg, rod, s_init, setup


def random_corr(seed=1, scale=0.3):
    """A network with a nonzero last layer, so the correction is active."""
    w = learned.init_mlp(seed)
    rng = np.random.default_rng(seed)
    W, b = w[-1]
    return w[:-1] + ((jnp.asarray(scale * rng.standard_normal(W.shape)), b),)


def program(s_init, n=20):
    B = sc.bspline_basis(n, 5)
    rng = np.random.default_rng(0)
    ctrl, rot = 0.03 * rng.standard_normal((4, 3)), 0.3 * rng.standard_normal((4, 3))
    return sc.commands(np.asarray(s_init.q[-3:]), B, ctrl, rot)


def test_zero_init_is_baseline():
    cfg, rod, s_init, setup = small_scene()
    P, Rv = program(s_init)
    opt = sc.options(cfg)
    _, q0 = sim.rollout(s_init, rod, P, Rv, setup, opt)
    _, q1 = sim.rollout(s_init, rod._replace(corr=learned.init_mlp(0)), P, Rv, setup, opt)
    np.testing.assert_allclose(np.asarray(q1), np.asarray(q0), atol=1e-14)


def test_density_vanishes_with_gradient_at_rest():
    w = random_corr()
    g = jax.grad(learned.density, argnums=(1, 2))(w, jnp.zeros(2), 0.0)
    assert float(learned.density(w, jnp.zeros(2), 0.0)) == 0.0
    assert np.abs(np.asarray(g[0])).max() == 0.0 and float(g[1]) == 0.0


def test_density_has_no_quadratic_part():
    """The learned term changes the law only at O(strain^4): EI, GJ stay the small-strain stiffness."""
    w = random_corr()
    h_k = jax.hessian(lambda k: learned.density(w, k, 0.0))(jnp.zeros(2))
    h_t = jax.grad(jax.grad(lambda t: learned.density(w, jnp.zeros(2), t)))(0.0)
    assert np.abs(np.asarray(h_k)).max() < 1e-14 and abs(float(h_t)) < 1e-14


def test_assembled_jacobian_matches_autodiff():
    cfg, rod, s_init, setup = small_scene()
    rod = rod._replace(corr=random_corr())
    rng = np.random.default_rng(3)
    q = s_init.q + 1e-3 * rng.standard_normal(s_init.q.shape)
    f, J = st.residual_and_jacobian(q, s_init, rod, cfg.dt)
    f_ad = st.residual(q, s_init, rod, cfg.dt)
    J_ad = jax.jacfwd(st.residual)(q, s_init, rod, cfg.dt)
    np.testing.assert_allclose(np.asarray(f), np.asarray(f_ad), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(J), np.asarray(J_ad), rtol=1e-8,
                               atol=1e-8 * np.abs(np.asarray(J_ad)).max())


def test_adjoint_gradient_wrt_weights():
    cfg, rod, s_init, setup = small_scene()
    opt = sc.options(cfg, tol=1e-12)
    P, Rv = program(s_init)
    w0 = random_corr()
    flat, unravel = ravel_pytree(w0)

    def loss(x):
        _, qs = sim.rollout(s_init, rod._replace(corr=unravel(x)), P, Rv, setup, opt)
        return jnp.sum(qs[:, 12:15] ** 2)

    g = np.asarray(jax.grad(loss)(flat))
    lj = jax.jit(loss)
    rng = np.random.default_rng(5)
    h = 1e-5
    for _ in range(3):        # random directions
        d = rng.standard_normal(flat.shape)
        d /= np.linalg.norm(d)
        fd = (lj(flat + h * d) - lj(flat - h * d)) / (2 * h)
        np.testing.assert_allclose(float(g @ d), float(fd), rtol=1e-5,
                                   atol=1e-7 * np.abs(g).max())
