"""Implicit-Euler stepper: homework 3 trajectory, adjoint gradients, gripper BCs."""

import jax
import jax.numpy as jnp
import numpy as np

import cable_twin  # noqa: F401
from cable_twin import boundary as bd
from cable_twin import geometry as geo
from cable_twin import rod as rodm
from cable_twin import scenario as sc
from cable_twin import sim
from cable_twin import stepper as st


def test_trajectory_matches_hw3(hw3):
    _, custom_der = hw3
    nv, L, E, natR, dt = 8, 0.2, 1e7, 0.02, 0.01
    rod, s = rodm.make_rod(geo.arc_nodes(nv, L, natR), E, 0.5, 1000.0, 1e-3,
                           mass_lengths=np.full(nv - 1, L / (nv - 1)))
    bc = st.Constraints.from_fixed(np.arange(7), geo.n_dof(nv))
    opt = st.SolverOptions(dt=dt, tol=1e-12)
    stepj = jax.jit(lambda s: st.step_with_info(s, rod, s.q[:7], bc, opt))
    p = custom_der.set_up(nv, L, E, [0, 0, -9.81], natR)
    p["tol"] = 1e-12
    for _ in range(15):
        s, (ok, _, _) = stepj(s)
        p = custom_der.step(p, dt)
        assert bool(ok)
        # Not bit-identical by design: homework 3's hand-derived forces are exact
        # only at freshly updated frames (q = q_prev); here the energy is also
        # differentiated through the time-parallel transport, which differs at
        # O(|q - q_prev|). Observed after 15 steps: 1.5e-8 m and 4e-7 rad.
        d = np.abs(np.asarray(s.q) - p["q0"])
        theta = np.arange(len(d)) % 4 == 3
        assert d[~theta].max() < 1e-7 and d[theta].max() < 1e-5


def small_scene():
    cfg = sc.CableConfig(nv=7, settle_move=0.2, settle_hold=0.2)
    rod, s0 = sc.make(cfg)
    s_init, setup = sc.settle(cfg, rod, s0)
    return cfg, rod, s_init, setup


def test_gripper_holds_prescribed_pose():
    cfg, rod, s_init, setup = small_scene()
    p = np.asarray(s_init.q[-3:]) + np.array([0.0, 0.02, 0.01])
    rv = np.array([0.3, 0.0, 0.2])
    R = np.asarray(bd.rotvec_to_matrix(rv))
    s = st.step(s_init, rod, bd.bc_values(setup, s_init, p, R), setup.bc, sc.options(cfg))
    x = geo.positions(np.asarray(s.q))
    np.testing.assert_allclose(x[-1], p, atol=1e-12)
    t = (x[-1] - x[-2]) / np.linalg.norm(x[-1] - x[-2])
    np.testing.assert_allclose(t, R @ np.asarray(setup.ref.t0), atol=1e-12)
    a2 = np.cross(t, np.asarray(s.a1[-1]))
    m1 = np.cos(s.q[-4]) * np.asarray(s.a1[-1]) + np.sin(s.q[-4]) * a2
    np.testing.assert_allclose(m1, R @ np.asarray(setup.ref.m1_0), atol=1e-10)
    np.testing.assert_allclose(np.asarray(s.q[:7]), np.asarray(setup.clamp_values), atol=0)


def test_adjoint_matches_finite_differences():
    cfg, rod, s_init, setup = small_scene()
    opt = sc.options(cfg, tol=1e-12)
    B = sc.bspline_basis(20, 5)
    ps = np.asarray(s_init.q[-3:])
    rng = np.random.default_rng(0)
    ctrl, rot = 0.03 * rng.standard_normal((4, 3)), 0.3 * rng.standard_normal((4, 3))

    def loss(EI, c, ctrl):
        P, Rv = sc.commands(ps, B, ctrl, rot)
        _, qs = sim.rollout(s_init, rod._replace(EI=EI, damping=c), P, Rv, setup, opt)
        return jnp.sum(qs[:, 4 * 3:4 * 3 + 3] ** 2)

    g = jax.grad(loss, argnums=(0, 1, 2))(rod.EI, rod.damping, ctrl)
    lj = jax.jit(loss)
    h = 1e-5
    fd_EI = (lj(rod.EI * (1 + h), rod.damping, ctrl) - lj(rod.EI * (1 - h), rod.damping, ctrl)) / (2 * h * rod.EI)
    fd_c = (lj(rod.EI, rod.damping * (1 + h), ctrl) - lj(rod.EI, rod.damping * (1 - h), ctrl)) / (2 * h * rod.damping)
    d = np.zeros_like(ctrl)
    d[1, 2] = 1e-6
    fd_u = (lj(rod.EI, rod.damping, ctrl + d) - lj(rod.EI, rod.damping, ctrl - d)) / 2e-6
    np.testing.assert_allclose(g[0], fd_EI, rtol=1e-5)
    np.testing.assert_allclose(g[1], fd_c, rtol=1e-5)
    np.testing.assert_allclose(g[2][1, 2], fd_u, rtol=1e-5)
