"""Fail-fast tests supplied in MAE 263F Homework 1.

Run from the homework_1 directory with:

    python test_functions.py
"""

from types import SimpleNamespace

import numpy as np

from functions import (
    dampingForce,
    dampingForceExplicit,
    dampingJacobian,
    explicitEulerStep,
    getFJ,
    gradEs,
    hessEs,
    implicitEulerStep,
)


EXACT_ATOL = 1e-12
SIX_DECIMAL_ATOL = 5e-7


def params(m, k, b, g, dt, eps=1e-8):
    """Construct the attribute-style parameter object expected by getFJ."""
    return SimpleNamespace(
        m=np.asarray(m, dtype=float),
        k=np.asarray(k, dtype=float),
        b=np.asarray(b, dtype=float),
        g=float(g),
        dt=float(dt),
        eps=float(eps),
    )


def check(name, actual, expected, atol=EXACT_ATOL):
    """Check one result and print a useful message before failing."""
    actual = np.asarray(actual)
    expected = np.asarray(expected)

    try:
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=atol)
    except AssertionError:
        print(f"FAIL: {name}")
        print("actual:")
        print(actual)
        print("expected:")
        print(expected)
        raise

    print(f"PASS: {name}")


def newton_residual_after_one_update(x_old, u_old, p):
    """Return the free residual after exactly one Newton update."""
    x_new = np.asarray(x_old, dtype=float).copy()
    free = np.arange(1, x_new.size)

    f, J = getFJ(x_new, x_old, u_old, p)
    delta_x = np.linalg.solve(J[np.ix_(free, free)], f[free])
    x_new[free] -= delta_x

    f_updated, _ = getFJ(x_new, x_old, u_old, p)
    return f_updated[free]


def run_tests():
    # 1. Spring gradient
    check("1. Spring gradient", gradEs(0, 0.1, 10), [-1, 1])

    # 2. Spring Hessian
    check(
        "2. Spring Hessian",
        hessEs(10),
        [[10, -10], [-10, 10]],
    )

    # 3. Damper force
    check(
        "3. Damper force",
        dampingForce(0, 0.01, 0, 0, 2, 0.01),
        [-2, 2],
    )

    # 4. Damper Jacobian
    check(
        "4. Damper Jacobian",
        dampingJacobian(2, 0.01),
        [[200, -200], [-200, 200]],
    )

    # 5. Assembly: stiffness only
    stiffness_params = params(
        m=[0, 0, 0, 0],
        k=[0, 1, 2, 3],
        b=[0, 0, 0, 0],
        g=0,
        dt=1,
    )
    zeros4 = np.zeros(4)
    _, J_stiffness = getFJ(zeros4, zeros4, zeros4, stiffness_params)
    check(
        "5. Assembly (stiffness only)",
        J_stiffness[1:, 1:],
        [[3, -2, 0], [-2, 5, -3], [0, -3, 3]],
    )

    # Shared data for Tests 6, 8, and 9
    chain_params = params(
        m=[0, 1, 2, 3],
        k=[0, 10, 20, 30],
        b=[0, 1, 2, 3],
        g=9.8,
        dt=0.1,
    )
    chain_x_old = np.array([0, 0, 0, 0], dtype=float)
    chain_u_old = np.array([0, 0.1, 0.2, 0.3], dtype=float)
    chain_x_trial = np.array([0, 0.01, 0.03, 0.06], dtype=float)

    # 6. Assembly: all terms
    f_all, J_all = getFJ(
        chain_x_trial,
        chain_x_old,
        chain_u_old,
        chain_params,
    )
    check("6a. Assembly (all terms), residual", f_all[1:], [-10.4, -18.6, -18.6])
    check(
        "6b. Assembly (all terms), Jacobian",
        J_all[1:, 1:],
        [[160, -40, 0], [-40, 300, -60], [0, -60, 360]],
    )

    # 7. One implicit Euler step: free fall
    free_fall_params = params(
        m=[0, 1],
        k=[0, 0],
        b=[0, 0],
        g=9.8,
        dt=0.01,
    )
    zeros2 = np.zeros(2)
    free_fall_x, free_fall_u = implicitEulerStep(
        zeros2.copy(),
        zeros2.copy(),
        free_fall_params,
    )
    check("7a. Free-fall step, x_new", free_fall_x, [0, 0.00098])
    check("7b. Free-fall step, u_new", free_fall_u, [0, 0.098])

    # 8. One implicit Euler step: full chain
    chain_x_new, chain_u_new = implicitEulerStep(
        chain_x_old.copy(),
        chain_u_old.copy(),
        chain_params,
    )
    check(
        "8a. Full-chain step, x_new",
        chain_x_new,
        [0, 0.096696, 0.116786, 0.126131],
        atol=SIX_DECIMAL_ATOL,
    )
    check(
        "8b. Full-chain step, u_new",
        chain_u_new,
        [0, 0.966964, 1.167857, 1.261310],
        atol=SIX_DECIMAL_ATOL,
    )

    # 9. Newton convergence after exactly one update
    free_fall_residual = newton_residual_after_one_update(
        zeros2,
        zeros2,
        free_fall_params,
    )
    chain_residual = newton_residual_after_one_update(
        chain_x_old,
        chain_u_old,
        chain_params,
    )
    check(
        "9a. One-update Newton residual (free fall)",
        free_fall_residual,
        np.zeros_like(free_fall_residual),
    )
    check(
        "9b. One-update Newton residual (full chain)",
        chain_residual,
        np.zeros_like(chain_residual),
    )

    # Direct check of the explicit damping-force helper.
    check(
        "Explicit damper force helper",
        dampingForceExplicit(0, 1, 2),
        [-2, 2],
    )

    # 10. One explicit Euler step: single spring
    single_spring_params = params(
        m=[0, 1],
        k=[0, 1],
        b=[0, 0],
        g=0,
        dt=0.1,
    )
    single_x_new, single_u_new = explicitEulerStep(
        np.array([0, 1], dtype=float),
        np.array([0, 0], dtype=float),
        single_spring_params,
    )
    check("10a. Explicit single-spring step, x_new", single_x_new, [0, 1])
    check("10b. Explicit single-spring step, u_new", single_u_new, [0, -0.1])

    # 11. One explicit Euler step: full chain
    explicit_x_new, explicit_u_new = explicitEulerStep(
        chain_x_trial.copy(),
        chain_u_old.copy(),
        chain_params,
    )
    check("11a. Explicit full-chain step, x_new", explicit_x_new, [0, 0.02, 0.05, 0.09])
    check("11b. Explicit full-chain step, u_new", explicit_u_new, [0, 1.12, 1.21, 1.24])

    print("\nAll Homework 1 tests passed.")


if __name__ == "__main__":
    run_tests()
