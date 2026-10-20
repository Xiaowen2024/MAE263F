"""Checks for Homework 2, Part 2: simply supported tubular beam.

Run from the homework_2 directory:

    python3 test_beam_bending.py
"""

import numpy as np

from beam_bending import simulate


def check_close(name, actual, expected, rtol=1e-8, atol=1e-12):
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
    print(f"PASS: {name}")


def run_tests():
    # Assignment parameters and supplied reference values.
    nv = 50
    rod_length = 1.0
    r_outer = 0.013
    r_inner = 0.011
    youngs_modulus = 70e9
    density = 2700.0
    load_position = 0.75

    delta_l = rod_length / (nv - 1)
    area = np.pi * (r_outer**2 - r_inner**2)
    second_moment = np.pi / 4 * (r_outer**4 - r_inner**4)
    ei = youngs_modulus * second_moment
    ea = youngs_modulus * area
    mass_per_dof = density * area * delta_l

    check_close("deltaL", delta_l, 1.0 / 49.0)
    check_close("EI", ei, 765.29, rtol=5e-5)
    check_close("EA", ea, 1.0556e7, rtol=5e-5)
    check_close("lumped mass", mass_per_dof, 8.309e-3, rtol=5e-5)

    node_positions = np.arange(nv) * delta_l
    loaded_node = int(np.argmin(np.abs(node_positions - load_position)))
    loaded_y_dof = 2 * loaded_node + 1
    fixed_idx = np.array([0, 1, 2 * nv - 1])
    free_idx = np.setdiff1d(np.arange(2 * nv), fixed_idx)

    assert loaded_node == 37
    assert loaded_y_dof == 75
    assert free_idx.size == 97
    print("PASS: loaded node is node 38 / Python index 37 / y-DOF q[75]")
    print("PASS: 97 free DOFs")

    # With no load, the initially straight and stationary beam must stay put.
    t0, y_max0, q0 = simulate(
        nv, 1e-3, 1e-3, load_position, 0.0,
        RodLength=rod_length,
        R_outer=r_outer,
        r_inner=r_inner,
        Y=youngs_modulus,
        rho_beam=density,
    )
    check_close("zero-load x coordinates", q0[0::2], node_positions)
    check_close("zero-load y coordinates", q0[1::2], np.zeros(nv))
    check_close("zero-load y_max", y_max0, np.zeros_like(t0))

    # A downward load should preserve supports and produce downward deflection.
    t, y_max, q = simulate(
        nv, 1e-3, 2e-3, load_position, 100.0,
        RodLength=rod_length,
        R_outer=r_outer,
        r_inner=r_inner,
        Y=youngs_modulus,
        rho_beam=density,
    )
    check_close("fixed support DOFs", q[fixed_idx], np.zeros(3))
    check_close("recorded y_max", y_max[-1], np.min(q[1::2]))
    assert q[loaded_y_dof] < 0.0
    assert y_max[-1] < 0.0
    assert np.all(np.isfinite(q))
    print("PASS: downward load produces downward displacement")
    print("PASS: finite loaded solution")

    # At t = 1 s the beam has settled; compare the simulated downward
    # deflection magnitude against Eq. (6), for several load magnitudes.
    c = min(load_position, rod_length - load_position)
    loads = np.array([1.0, 10.0, 100.0])
    simulated_deflections = []
    for load in loads:
        _, y_max_load, _ = simulate(
            nv, 1e-2, 1.0, load_position, load,
            RodLength=rod_length,
            R_outer=r_outer,
            r_inner=r_inner,
            Y=youngs_modulus,
            rho_beam=density,
        )
        # y_max is negative because +y points upward.
        simulated_deflections.append(-y_max_load[-1])

    simulated_deflections = np.asarray(simulated_deflections)
    eb_deflections = (
        loads * c * (rod_length**2 - c**2)**1.5
        / (9 * np.sqrt(3) * ei * rod_length)
    )
    np.testing.assert_allclose(
        simulated_deflections,
        eb_deflections,
        rtol=0.03,
        atol=1e-12,
    )
    print("PASS: t = 1 s deflection agrees with Euler-Bernoulli theory (< 3%)")
    for load, simulated, theory in zip(loads, simulated_deflections, eb_deflections):
        relative_error = (simulated - theory) / theory
        print(
            f"  P={load:g}: simulation={simulated:.6e} m, "
            f"Euler-Bernoulli={theory:.6e} m, error={relative_error:.3%}"
        )

    print("\nAll simply-supported-beam checks passed.")


if __name__ == "__main__":
    run_tests()
