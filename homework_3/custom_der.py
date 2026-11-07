import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from der_functions import (computeTangent, assignOrthonormalAdaptedFrame, computeSpaceParallel,
                           computeMaterialDirectors, getKappa, plotrod_simple,
                           computeTimeParallel, getRefTwist, getFs, getFb, getFt)


# ---------------------------------------------------------------------------
# set up helpers
# q = [x_1, y_1, z_1, theta^1, x_2, ..., x_nv, y_nv, z_nv], ndof = 4*nv - 1
# ---------------------------------------------------------------------------

def make_nodes(nv, L, natR):
    # set up node positions, also return edge length dl
    ne = nv - 1
    nodes = np.zeros((nv, 3))
    if natR == 0:
        # straight clamped-free rod along x (hw3 part 1)
        # first edge is in the clamp, free length L = last nv-2 edges
        # x_k = (k-2)*dl, so x_2 at origin and tip at x = L
        dl = L / (nv - 2)
        for c in range(nv):
            nodes[c, 0] = (c - 1) * dl
    else:
        # arc with natural radius natR, total arc length L (class example)
        dl = L / ne
        dTheta = (L / natR) * (1 / ne)
        for c in range(nv):
            nodes[c, 0] = natR * np.cos(c * dTheta)
            nodes[c, 1] = natR * np.sin(c * dTheta)
    return nodes, dl


def make_ref_lengths(nodes):
    nv = nodes.shape[0]
    ne = nv - 1

    # reference length for edges
    refLen = np.zeros(ne)
    for c in range(ne):
        refLen[c] = np.linalg.norm(nodes[c+1, :] - nodes[c, :])

    # voronoi length for nodes
    voronoiRefLen = np.zeros(nv)
    for c in range(nv):
        if c == 0:
            voronoiRefLen[c] = 0.5 * refLen[c]
        elif c == nv - 1:
            voronoiRefLen[c] = 0.5 * refLen[c-1]
        else:
            voronoiRefLen[c] = 0.5 * (refLen[c-1] + refLen[c])
    return refLen, voronoiRefLen


def make_stiffness(E, nu, r0):
    # circular cross section
    G  = E / (2 * (1 + nu))      # shear modulus
    EI = E * np.pi * r0**4 / 4   # bending
    GJ = G * np.pi * r0**4 / 2   # twisting
    EA = E * np.pi * r0**2       # stretching
    return EI, GJ, EA


def make_mass(nv, dl, rho, r0):
    ne = nv - 1
    ndof = 4 * nv - 1
    dm = np.pi * r0**2 * dl * rho  # mass per edge

    # set up mass vector
    massVector = np.zeros(ndof)

    # mass for nodes, half at the two ends
    for c in range(nv):
        ind = [4*c, 4*c+1, 4*c+2]
        if c == 0 or c == nv - 1:
            massVector[ind] = dm / 2
        else:
            massVector[ind] = dm

    # angular mass for edges
    for c in range(ne):
        massVector[4*c + 3] = 1/2 * dm * r0**2

    mMat = np.diag(massVector)
    return massVector, mMat


def make_gravity(massVector, nv, g):
    # set up external forces
    Fg = np.zeros(len(massVector))
    for c in range(nv):
        ind = [4*c, 4*c+1, 4*c+2]
        Fg[ind] = massVector[ind] * g
    return Fg


def make_frames(q0):
    # reference frame, space parallel transport at t=0
    tangent = computeTangent(q0)
    a1_first, a2_first = assignOrthonormalAdaptedFrame(tangent[0, :])
    a1, a2 = computeSpaceParallel(a1_first, q0)

    # material frame
    theta = q0[3::4]
    m1, m2 = computeMaterialDirectors(a1, a2, theta)
    return a1, a2, m1, m2


# ---------------------------------------------------------------------------
# set up
# ---------------------------------------------------------------------------

def set_up(N, L, E, g, natR, nu=0.5, rho=1000, r0=0.001):
    nv = N
    ndof = 4 * nv - 1
    g = np.asarray(g, dtype=float)

    # geometry
    nodes, dl = make_nodes(nv, L, natR)
    refLen, voronoiRefLen = make_ref_lengths(nodes)

    # set up DOF vector
    # generalized coords, theta starts at 0
    q0 = np.zeros(ndof)
    for c in range(nv):
        q0[[4*c, 4*c+1, 4*c+2]] = nodes[c, :]
    u = np.zeros(ndof)  # velocity

    # stiffness and newton tolerance
    EI, GJ, EA = make_stiffness(E, nu, r0)
    tol = EI / L**2 * 1e-3

    # mass and gravity
    massVector, mMat = make_mass(nv, dl, rho, r0)
    Fg = make_gravity(massVector, nv, g)

    # frames
    a1, a2, m1, m2 = make_frames(q0)

    # natural curvature, natural twist, reference twist
    kappaBar = getKappa(q0, m1, m2)
    twistBar = np.zeros(nv)
    refTwist = np.zeros(nv)

    # boundary conditions
    # clamp first two nodes and first theta
    fixedIndex = np.arange(0, 7)
    freeIndex = np.arange(7, ndof)

    return dict(
        # state, updated every step
        q0=q0, u=u, a1=a1, a2=a2,
        # constants
        refTwist=refTwist, massVector=massVector, mMat=mMat,
        EA=EA, EI=EI, GJ=GJ,
        refLen=refLen, voronoiRefLen=voronoiRefLen,
        kappaBar=kappaBar, twistBar=twistBar, Fg=Fg,
        fixedIndex=fixedIndex, freeIndex=freeIndex, tol=tol,
    )

def objfun(qGuess, q0, u, a1, a2,
           freeIndex, dt, tol,
           refTwist, massVector, mMat,
           EA, refLen, EI, GJ, voronoiRefLen,
           kappaBar, twistBar, Fg, verbose=False):
    q = qGuess
    iter = 0
    error = 10 * tol

    while error > tol:
        a1Iterate, a2Iterate = computeTimeParallel(a1, q0, q)
        tangent = computeTangent(q)
        refTwist_iterate = getRefTwist(a1Iterate, tangent, refTwist)
        theta = q[3::4]
        m1, m2 = computeMaterialDirectors(a1Iterate, a2Iterate, theta)

        Fb, Jb = getFb(q, m1, m2, kappaBar, EI, voronoiRefLen)
        Ft, Jt = getFt(q, refTwist_iterate, twistBar, GJ, voronoiRefLen)
        Fs, Js = getFs(q, EA, refLen)

        Forces = Fb + Ft + Fs + Fg
        JForces = Jb + Jt + Js
        f = np.dot(mMat / dt, (q - q0) / dt - u) - Forces
        J = mMat / dt**2 - JForces
        f_free = f[freeIndex]
        J_free = J[np.ix_(freeIndex, freeIndex)]
        dq_free = np.linalg.solve(J_free, f_free)

        q[freeIndex] = q[freeIndex] - dq_free
        error = np.sum(np.abs(f_free))
        iter += 1

    if verbose:
        print(f'Iter={iter}, error={error:.6f}')
    u = (q - q0) / dt
    a1 = a1Iterate
    a2 = a2Iterate
    return q, u, a1, a2

def step(params, dt, verbose=False):
    # call objfun to update q, u, a1, a2
    q0 = params['q0']
    qGuess = q0.copy()  # objfun changes qGuess in place
    q, u, a1, a2 = objfun(qGuess, q0, params['u'], params['a1'], params['a2'],
                          params['freeIndex'], dt, params['tol'], params['refTwist'],
                          params['massVector'], params['mMat'],
                          params['EA'], params['refLen'],
                          params['EI'], params['GJ'], params['voronoiRefLen'],
                          params['kappaBar'], params['twistBar'],
                          params['Fg'], verbose=verbose)

    # write new state back
    params['q0'] = q
    params['u'] = u
    params['a1'] = a1
    params['a2'] = a2
    return params


def run(N, L, E, g, natR, dt, totalTime, nu=0.5, rho=1000, r0=0.001, verbose=False):
    params = set_up(N, L, E, g, natR, nu=nu, rho=rho, r0=r0)

    # time stepping loop
    Nsteps = round(totalTime / dt)  # range needs an int
    for c in range(Nsteps):
        params = step(params, dt, verbose=verbose)

    return params['q0']  # final DOF vector
