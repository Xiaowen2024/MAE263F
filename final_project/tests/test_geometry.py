"""geometry helpers against homework 3's set-up functions."""

import numpy as np
import pytest

from cable_twin import geometry as geo


@pytest.mark.parametrize("natR", [0.02, 0.0], ids=["curved", "straight"])
def test_setup_matches_hw3(hw3, natR):
    _, custom_der = hw3
    nv, L, rho, r0 = 20, 0.2, 1000.0, 1e-3

    ref_nodes, dl = custom_der.make_nodes(nv, L, natR)
    nodes = geo.arc_nodes(nv, L, natR) if natR > 0 else geo.hw3_clamped_straight_nodes(nv, L)
    np.testing.assert_allclose(nodes, ref_nodes, atol=1e-15)

    ref_len, ref_vor = custom_der.make_ref_lengths(ref_nodes)
    np.testing.assert_allclose(geo.edge_lengths(nodes), ref_len, rtol=1e-12)
    np.testing.assert_allclose(geo.voronoi_lengths(ref_len), ref_vor, rtol=1e-12)

    ref_mass, _ = custom_der.make_mass(nv, dl, rho, r0)
    # homework 3 uses the arc length per edge (dl) for mass, not the chord length
    np.testing.assert_allclose(geo.mass_vector(np.full(nv - 1, dl), rho, r0), ref_mass, rtol=1e-12)

    q = geo.pack(nodes)
    np.testing.assert_allclose(geo.positions(q), nodes)
    assert len(q) == geo.n_dof(nv) and geo.n_vertices(len(q)) == nv
