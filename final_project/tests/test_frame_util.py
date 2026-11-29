"""frame_util (vectorized, branch-free) against the homework 3 originals."""

import numpy as np
import pytest

from cable_twin import frame_util as fu
from cable_twin import geometry as geo

rng = np.random.default_rng(0)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def random_rod(nv=12, noise=0.3):
    nodes = geo.straight_nodes(nv, 0.2) + noise * 0.02 * rng.standard_normal((nv, 3))
    return geo.pack(nodes, rng.uniform(-1, 1, nv - 1))


def test_parallel_transport_matches_hw3(hw3):
    der, _ = hw3
    t1 = unit(rng.standard_normal((50, 3)))
    t2 = unit(t1 + 0.5 * rng.standard_normal((50, 3)))
    u = rng.standard_normal((50, 3))
    ours = fu.parallel_transport(u, t1, t2)
    ref = np.array([der.parallel_transport(u[i], t1[i], t2[i]) for i in range(50)])
    np.testing.assert_allclose(ours, ref, atol=1e-12)


def test_parallel_transport_properties():
    t1 = unit(rng.standard_normal((20, 3)))
    t2 = unit(rng.standard_normal((20, 3)))
    np.testing.assert_allclose(fu.parallel_transport(t1, t1, t2), t2, atol=1e-12)
    u = rng.standard_normal((20, 3))
    np.testing.assert_allclose(np.linalg.norm(fu.parallel_transport(u, t1, t2), axis=1),
                               np.linalg.norm(u, axis=1), rtol=1e-12)
    np.testing.assert_allclose(fu.parallel_transport(u, t1, t1), u, atol=1e-12)


def test_signed_angle_matches_hw3(hw3):
    der, _ = hw3
    n = unit(rng.standard_normal((30, 3)))
    u = unit(np.cross(n, rng.standard_normal((30, 3))))
    v = unit(np.cross(n, rng.standard_normal((30, 3))))
    ref = np.array([der.signedAngle(u[i], v[i], n[i]) for i in range(30)])
    np.testing.assert_allclose(fu.signed_angle(u, v, n), ref, atol=1e-12)


def test_frames_twist_and_curvature_match_hw3(hw3):
    der, _ = hw3
    q0 = random_rod()
    q1 = q0 + 0.002 * rng.standard_normal(q0.shape)

    a1_first, _ = der.assignOrthonormalAdaptedFrame(der.computeTangent(q0)[0])
    a1s, a2s = fu.space_parallel_frame(q0, a1_first)
    r1, r2 = der.computeSpaceParallel(a1_first, q0)
    np.testing.assert_allclose(a1s, r1, atol=1e-12)
    np.testing.assert_allclose(a2s, r2, atol=1e-12)

    a1t, a2t = fu.time_parallel_frame(a1s, q0, q1)
    r1, r2 = der.computeTimeParallel(a1s, q0, q1)
    np.testing.assert_allclose(a1t, r1, atol=1e-12)
    np.testing.assert_allclose(a2t, r2, atol=1e-12)

    t = fu.tangents(q1)
    guess = 0.1 * rng.standard_normal(len(q1) // 4 - 1)
    ref = der.getRefTwist(a1t, t, np.concatenate([[0.0], guess, [0.0]]))[1:-1]
    np.testing.assert_allclose(fu.reference_twist(a1t, t, guess), ref, atol=1e-12)

    m1, m2 = fu.material_frame(a1t, a2t, q1[3::4])
    rm1, rm2 = der.computeMaterialDirectors(a1t, a2t, q1[3::4])
    np.testing.assert_allclose(m1, rm1, atol=1e-12)
    np.testing.assert_allclose(fu.curvature(q1, m1, m2), der.getKappa(q1, m1, m2)[1:-1], atol=1e-12)
