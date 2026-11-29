"""JAX elastic energies against homework 3, plus autodiff consistency checks.

Forces equal homework 3's exactly when the reference frame was just updated to
the current configuration (q = q_prev). The Jacobians are NOT compared to
homework 3: the hand-derived bend/twist Hessians are approximations (they are
not even symmetric), while autodiff gives the exact Hessian of the energy.
They are checked against finite differences instead.
"""

import jax
import numpy as np
import pytest

import cable_twin  # noqa: F401  (enables float64)
from cable_twin import elastics as el
from cable_twin import frame_util as fu
from cable_twin import geometry as geo

E, R0 = 1.0e7, 1.0e-3
EA, EI, GJ = E * np.pi * R0**2, E * np.pi * R0**4 / 4, E / 3 * np.pi * R0**4 / 2


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(2)
    nv = 12
    nodes = geo.arc_nodes(nv, 0.2, 0.02)
    q0 = geo.pack(nodes)
    ref_len = geo.edge_lengths(nodes)
    vor = geo.voronoi_lengths(ref_len)
    a1, a2 = fu.space_parallel_frame(q0)
    m1, m2 = fu.material_frame(a1, a2, q0[3::4])
    kappa_bar = np.asarray(fu.curvature(q0, m1, m2))

    # previous converged state: a deformed configuration with its frames
    qp = q0 + 2e-3 * rng.standard_normal(q0.shape)
    a1p, a2p = fu.time_parallel_frame(a1, q0, qp)
    rtp = fu.reference_twist(a1p, fu.tangents(qp), np.zeros(nv - 2))
    return dict(nv=nv, rng=rng, ref_len=ref_len, vor=vor, kappa_bar=kappa_bar,
                qp=qp, a1p=np.asarray(a1p), a2p=np.asarray(a2p), rtp=np.asarray(rtp))


def ours(s, q):
    vor = s["vor"][1:-1]
    return {
        "stretch": el.stretch_forces(q, s["ref_len"], EA),
        "bend": el.bend_forces(q, s["a1p"], s["qp"], s["rtp"], s["kappa_bar"], vor, EI),
        "twist": el.twist_forces(q, s["a1p"], s["qp"], s["rtp"], np.zeros(s["nv"] - 2), vor, GJ),
    }


def test_forces_match_hw3_at_fresh_frames(hw3, setup):
    der, _ = hw3
    s, nv, q = setup, setup["nv"], setup["qp"]
    m1, m2 = der.computeMaterialDirectors(s["a1p"], s["a2p"], q[3::4])
    kb = np.zeros((nv, 2))
    kb[1:-1] = s["kappa_bar"]
    rt = np.zeros(nv)
    rt[1:-1] = s["rtp"]
    ref = {
        "stretch": der.getFs(q, EA, s["ref_len"])[0],
        "bend": der.getFb(q, m1, m2, kb, EI, s["vor"])[0],
        "twist": der.getFt(q, rt, np.zeros(nv), GJ, s["vor"])[0],
    }
    for name, (F, _) in ours(s, q).items():
        F = np.asarray(F)
        assert np.linalg.norm(F - ref[name]) <= 1e-10 * np.linalg.norm(ref[name]), name


def test_jacobians_are_symmetric_and_match_finite_differences(setup):
    s = setup
    q = s["qp"] + 1e-4 * s["rng"].standard_normal(s["qp"].shape)
    h = 1e-7
    for name in ("stretch", "bend", "twist"):
        F, J = (np.asarray(a) for a in ours(s, q)[name])
        assert np.allclose(J, J.T, rtol=0, atol=1e-10 * np.abs(J).max()), name
        cols = s["rng"].choice(len(q), 8, replace=False)
        for c in cols:
            dq = np.zeros_like(q)
            dq[c] = h
            fd = (np.asarray(ours(s, q + dq)[name][0]) - np.asarray(ours(s, q - dq)[name][0])) / (2 * h)
            assert np.linalg.norm(fd - J[:, c]) <= 1e-5 * np.abs(J).max() + 1e-12, (name, c)


def test_jit_and_gradient_wrt_stiffness(setup):
    s = setup
    nt = np.zeros(s["nv"] - 2)
    vor = s["vor"][1:-1]

    def energy(q, EA_, EI_, GJ_):
        return el.elastic_energy(q, s["a1p"], s["qp"], s["rtp"], s["ref_len"], s["kappa_bar"], nt,
                                 vor, EA_, EI_, GJ_)

    q = s["qp"] + 1e-4 * s["rng"].standard_normal(s["qp"].shape)
    E_total = jax.jit(energy)(q, EA, EI, GJ)
    dE = jax.grad(energy, argnums=(1, 2, 3))(q, EA, EI, GJ)
    # energy is linear in each stiffness: E = EA*dE/dEA + EI*dE/dEI + GJ*dE/dGJ
    assert np.isclose(EA * dE[0] + EI * dE[1] + GJ * dE[2], E_total, rtol=1e-10)
    # force from the total energy matches the assembled forces
    F_auto = -jax.grad(energy)(q, EA, EI, GJ)
    F_sum = sum(np.asarray(F) for F, _ in ours(s, q).values())
    np.testing.assert_allclose(F_auto, F_sum, rtol=1e-9, atol=1e-12 * np.abs(F_sum).max())
