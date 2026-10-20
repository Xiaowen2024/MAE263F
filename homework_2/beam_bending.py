"""
Falling elastic beam with N nodes in a viscous fluid (Section 4.3, Assignment 2).

Implicit Euler time stepping with Newton's method. The gradients and Hessians of
the elastic energies (gradEb, hessEb, gradEs, hessEs) are in ../appendix.

Run from anywhere, e.g.:  python3 src/main_falling_beam_n_nodes.py
"""

import os
import sys

import numpy as np
try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:  # Allows non-plotting checks without matplotlib.
    plt = None

# Make ../appendix importable regardless of the current working directory
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'appendix'))

from gradEb import gradEb
from hessEb import hessEb
from gradEs import gradEs
from hessEs import hessEs


# ---------------------------------------------------------------------------
# Elastic forces: assemble over all bending and stretching springs
# ---------------------------------------------------------------------------

def getFb(q, EI, deltaL):
    """Bending force Fb = -dE_b/dq and its Jacobian Jb = -d2E_b/dq2."""
    ndof = q.size
    nv = ndof // 2
    Fb = np.zeros(ndof)
    Jb = np.zeros((ndof, ndof))

    for k in range(1, nv - 1):  # bending springs at the interior nodes
        ind = np.arange(2*k - 2, 2*k + 4)  # x_{k-1}, y_{k-1}, x_k, y_k, x_{k+1}, y_{k+1}
        Fb[ind] -= gradEb(*q[ind], 0, deltaL, EI)
        Jb[np.ix_(ind, ind)] -= hessEb(*q[ind], 0, deltaL, EI)

    return Fb, Jb


def getFs(q, EA, deltaL):
    """Stretching force Fs = -dE_s/dq and its Jacobian Js = -d2E_s/dq2."""
    ndof = q.size
    nv = ndof // 2
    Fs = np.zeros(ndof)
    Js = np.zeros((ndof, ndof))

    for k in range(nv - 1):  # stretching springs between nodes k and k+1
        ind = np.arange(2*k, 2*k + 4)  # x_k, y_k, x_{k+1}, y_{k+1}
        Fs[ind] -= gradEs(*q[ind], deltaL, EA)
        Js[np.ix_(ind, ind)] -= hessEs(*q[ind], deltaL, EA)

    return Fs, Js

def objfun(q_guess, q_old, u_old, dt, tol, maximum_iter,
           m, mMat, EI, EA, F_ext, deltaL, n):
    """Solve for q_new. Returns (q_new, flag); flag = -1 if Newton did not converge."""
    q_new = q_guess.copy()
    iter_count = 0
    error = tol * 10
    fixed_idx = np.array([0, 1, 2 * n - 1])
    free_idx = np.setdiff1d(np.arange(2 * n), fixed_idx)

    while error > tol:
        Fb, Jb = getFb(q_new, EI, deltaL)
        Fs, Js = getFs(q_new, EA, deltaL)

        # Equations of motion and Jacobian
        f = m * (q_new - q_old) / dt**2 - m * u_old / dt - (Fb + Fs + F_ext)
        J = mMat / dt**2 - (Jb + Js)

        f_free = f[free_idx]
        J_free = J[np.ix_(free_idx, free_idx)]

        q_new[free_idx] = q_new[free_idx] - np.linalg.solve(J_free, f_free)
        q_new[fixed_idx] = q_old[fixed_idx]
        error = np.linalg.norm(f_free)

        iter_count += 1
        if iter_count > maximum_iter:
            return q_new, -1

    return q_new, 1


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simulate(nv, dt, totalTime, d, P, plotShapes=False,
             RodLength=1.0, R_outer=0.013, r_inner=0.011,
             Y=70e9, rho_beam=2700.0):
    """
    Simulate a simply supported tubular beam with ``nv`` nodes.

    ``d`` and ``P`` are the point-load location and magnitude. ``RodLength``,
    ``R_outer``, ``r_inner``, ``Y``, and ``rho_beam`` set the tubular-beam
    geometry and material properties.

    Returns ``t, y_max, q``: time, the lowest nodal y-coordinate at every
    time step, and the final DOF vector q = [x1, y1, x2, y2, ...].
    """
    if nv < 3:
        raise ValueError('nv must be at least 3.')
    if not (0 < r_inner < R_outer):
        raise ValueError('Require 0 < r_inner < R_outer.')
    if not (0.0 <= d <= RodLength):
        raise ValueError('d must lie on the beam: 0 <= d <= RodLength.')

    ndof = 2 * nv

    # Geometry
    deltaL = RodLength / (nv - 1)

    # Tubular cross section and elastic stiffnesses
    area_tube = np.pi * (R_outer**2 - r_inner**2)
    second_moment = np.pi / 4 * (R_outer**4 - r_inner**4)
    EI = Y * second_moment
    EA = Y * area_tube

    # Newton solver settings
    maximum_iter = 100
    tol = EI / RodLength**2 * 1e-3

    # Uniform tubular-beam mass: the same lumped mass for every x/y DOF.
    mass_per_dof = rho_beam * area_tube * deltaL
    m = np.full(ndof, mass_per_dof)
    mMat = np.diag(m)

    # Initial conditions: straight beam along x, at rest
    q0 = np.zeros(ndof)
    q0[0::2] = np.arange(nv) * deltaL
    u = np.zeros(ndof)

    # Storage (index 0 is t = 0)
    Nsteps = round(totalTime / dt)
    t = np.arange(Nsteps + 1) * dt
    y_max = np.zeros(Nsteps + 1)
    y_max[0] = np.min(q0[1::2])

    node_positions = np.arange(nv) * deltaL
    node_ext = int(np.argmin(np.abs(node_positions - d)))
    F_ext = np.zeros(ndof)
    F_ext[2 * node_ext + 1] -= P

    if plotShapes:
        if plt is None:
            raise ImportError('plotShapes=True requires matplotlib.')
        plt.figure(1)
        plt.plot(q0[::2], q0[1::2], 'o-', label='t = 0 s')

    for timeStep in range(1, Nsteps + 1):
        q, flag = objfun(q0, q0, u, dt, tol, maximum_iter,
                         m, mMat, EI, EA, F_ext, deltaL, nv)
        if flag < 0:
            raise RuntimeError(f'Newton did not converge at t = {t[timeStep]:.4f} s')

        u = (q - q0) / dt
        q0 = q

        y_max[timeStep] = np.min(q[1::2])

        if plotShapes and timeStep%10 == 0:
            plt.figure(1)
            plt.clf()
            plt.plot(q[::2], q[1::2], 'o-', label=f't = {t[timeStep]:g} s')
            plt.title(f't={t[timeStep]:.6f}')  # Format the title with the current time
            plt.axis('equal')  # Set equal scaling
            plt.xlabel('x [m]')
            plt.ylabel('y [m]')
            plt.draw()
            plt.pause(0.01)  # Display the figure without blocking

    return t, y_max, q


# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------

def main():
    """Run the default Part 2 simply-supported-beam simulation."""
    nv = 50
    dt = 1e-2        # time step [s]
    totalTime = 1.0  # total simulation time [s]
    d = 0.75
    P = 100.0

    # This runs without matplotlib; plots are added below only if it is available.
    t, y_max, q = simulate(nv, dt, totalTime, d, P, plotShapes=False)
    print(f'N = {nv}, dt = {dt}: lowest nodal position = {y_max[-1]:.6f} m')

    if plt is None:
        return

    plt.figure(1)
    plt.plot(q[0::2], q[1::2], 'ko-')
    plt.axis('equal')
    plt.xlabel('x [m]')
    plt.ylabel('y [m]')
    plt.title(f'Final beam shape, t = {totalTime:g} s')
    plt.savefig('beam_bending_final_shape.png')

    plt.figure(2)
    plt.plot(t, y_max)
    plt.xlabel('Time, t [s]')
    plt.ylabel('Lowest nodal position, y_max [m]')
    plt.savefig('beam_ymax.png')

    plt.show()


if __name__ == '__main__':
    main()
