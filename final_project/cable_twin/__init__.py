"""cable_twin: DER simulator for the cable digital-twin project.

Refactored from homework_3/der_functions.py (layout follows dismech-python):
    geometry    DOF layout, initial shapes, reference lengths, lumped mass (NumPy, set-up only)
    frame_util  tangents, parallel transport, frames, reference twist, curvature (JAX)
    elastics    stretch / bend / twist energies, forces and Jacobians by autodiff (JAX)
    visualizer  plotting

Importing the package turns on float64 in JAX: Newton on a rod needs it
(EA / EI = 4 / r0^2 is about 4e6 for r0 = 1 mm).
"""

import jax

jax.config.update("jax_enable_x64", True)

from . import elastics, frame_util, geometry, visualizer  # noqa: E402

__all__ = ["elastics", "frame_util", "geometry", "visualizer"]
