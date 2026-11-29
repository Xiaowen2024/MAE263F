"""Rod geometry: DOF layout, initial node positions, reference lengths, mass.

DOF layout (same as homework 3):
    q = [x_0, y_0, z_0, theta^0, x_1, y_1, z_1, theta^1, ..., x_{nv-1}, y_{nv-1}, z_{nv-1}]
    ndof = 4 * nv - 1, theta^e lives on edge e (between node e and node e+1).
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# DOF index helpers
# ---------------------------------------------------------------------------

def n_dof(nv: int) -> int:
    return 4 * nv - 1


def n_vertices(ndof: int) -> int:
    return (ndof + 1) // 4


def node_dofs(i) -> np.ndarray:
    """Position DOF indices of node(s) i -> shape (..., 3)."""
    i = np.asarray(i)
    return 4 * i[..., None] + np.arange(3)


def theta_dof(e) -> np.ndarray:
    """Twist-angle DOF index of edge(s) e."""
    return 4 * np.asarray(e) + 3


def positions(q: np.ndarray) -> np.ndarray:
    """Node positions, shape (nv, 3)."""
    nv = n_vertices(len(q))
    return q[node_dofs(np.arange(nv))]


def thetas(q: np.ndarray) -> np.ndarray:
    """Edge twist angles, shape (ne,)."""
    return q[3::4]


def pack(nodes: np.ndarray, theta: np.ndarray | None = None) -> np.ndarray:
    """Build a DOF vector from node positions (nv, 3) and edge angles (ne,)."""
    nv = nodes.shape[0]
    q = np.zeros(n_dof(nv))
    q[node_dofs(np.arange(nv))] = nodes
    if theta is not None:
        q[3::4] = theta
    return q


# ---------------------------------------------------------------------------
# Initial shapes
# ---------------------------------------------------------------------------

def straight_nodes(nv: int, length: float, direction=(1.0, 0.0, 0.0), origin=(0.0, 0.0, 0.0)) -> np.ndarray:
    """nv equally spaced nodes on a straight line of total length `length`."""
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    s = np.linspace(0.0, length, nv)
    return np.asarray(origin, dtype=float) + s[:, None] * d


def hw3_clamped_straight_nodes(nv: int, length: float) -> np.ndarray:
    """Homework 3 straight cantilever: the first edge sits inside the clamp, so
    node 1 is at the origin and the free length `length` spans nv-2 edges."""
    dl = length / (nv - 2)
    nodes = np.zeros((nv, 3))
    nodes[:, 0] = (np.arange(nv) - 1) * dl
    return nodes


def arc_nodes(nv: int, length: float, radius: float) -> np.ndarray:
    """Planar arc in the xy-plane, natural radius `radius`, arc length `length`
    (homework 3 curved case)."""
    ne = nv - 1
    dtheta = (length / radius) / ne
    phi = np.arange(nv) * dtheta
    nodes = np.zeros((nv, 3))
    nodes[:, 0] = radius * np.cos(phi)
    nodes[:, 1] = radius * np.sin(phi)
    return nodes


# ---------------------------------------------------------------------------
# Reference lengths and mass
# ---------------------------------------------------------------------------

def edge_lengths(nodes: np.ndarray) -> np.ndarray:
    """Length of each edge, shape (ne,)."""
    return np.linalg.norm(np.diff(nodes, axis=0), axis=1)


def voronoi_lengths(ref_len: np.ndarray) -> np.ndarray:
    """Voronoi length of each node, shape (nv,): half of each adjacent edge."""
    vor = np.zeros(len(ref_len) + 1)
    vor[:-1] += 0.5 * ref_len
    vor[1:] += 0.5 * ref_len
    return vor


def mass_vector(ref_len: np.ndarray, density: float, radius: float) -> np.ndarray:
    """Lumped mass per DOF, shape (ndof,).

    Node mass = rho * A * voronoi length; edge angular mass = 1/2 * m_edge * r0^2.
    `ref_len` is the material length per edge. Homework 3 passes the arc length
    L / ne here (not the chord length), which differs by ~1% for its curved rod.
    """
    area = np.pi * radius**2
    nv = len(ref_len) + 1
    m = np.zeros(n_dof(nv))
    node_mass = density * area * voronoi_lengths(ref_len)
    m[node_dofs(np.arange(nv))] = node_mass[:, None]
    edge_mass = density * area * ref_len
    m[3::4] = 0.5 * edge_mass * radius**2
    return m
