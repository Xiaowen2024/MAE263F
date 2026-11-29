"""Plotting helpers (refactored from homework_3/der_functions.py).

Unlike the original plotrod, nothing here modifies its inputs, and nothing
calls plt.pause, so it works in scripts, tests and notebooks alike.
"""

from __future__ import annotations

import numpy as np

from .geometry import positions


def set_axes_equal(ax):
    """Equal aspect ratio for a 3D Matplotlib axis."""
    lims = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    mid = lims.mean(axis=1)
    half = 0.5 * np.max(lims[:, 1] - lims[:, 0])
    ax.set_xlim3d(mid[0] - half, mid[0] + half)
    ax.set_ylim3d(mid[1] - half, mid[1] + half)
    ax.set_zlim3d(mid[2] - half, mid[2] + half)


def plot_rod(q, ax=None, frames=None, title=None, director_scale=0.1):
    """Plot the centerline. `frames` is optional: any object (or dict-like via
    attributes) with some of a1, a2, m1, m2 as (ne, 3) arrays; those present are
    drawn at edge midpoints (a1, a2 dashed)."""
    import matplotlib.pyplot as plt

    if ax is None:
        ax = plt.figure().add_subplot(111, projection="3d")
    x = positions(np.asarray(q))  # accepts NumPy or JAX arrays
    ax.plot3D(x[:, 0], x[:, 1], x[:, 2], "ko-", markersize=3)
    ax.plot3D([x[0, 0]], [x[0, 1]], [x[0, 2]], "r^")

    if frames is not None:
        scale = director_scale * np.sum(np.linalg.norm(np.diff(x, axis=0), axis=1))
        mid = 0.5 * (x[:-1] + x[1:])
        styles = [("a1", "b--"), ("a2", "c--"), ("m1", "r-"), ("m2", "g-")]
        for name, style in styles:
            d = getattr(frames, name, None)
            if d is None:
                continue
            for p, v in zip(mid, scale * np.asarray(d)):
                ax.plot3D([p[0], p[0] + v[0]], [p[1], p[1] + v[1]], [p[2], p[2] + v[2]], style, linewidth=1.5)

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    if title is not None:
        ax.set_title(title)
    set_axes_equal(ax)
    return ax
