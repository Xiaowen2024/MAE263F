"""Shared set-up for the experiment scripts: paths, plot style, motion programs."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import cable_twin  # noqa: E402,F401  (float64)
from cable_twin import scenario as sc  # noqa: E402

RESULTS = PROJECT / "results"
FIGS = RESULTS / "figures"
RESULTS.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)

# Colors: first three categorical slots of a CVD-validated palette, gray for references.
BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#191919"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.edgecolor": "#666666",
    "axes.linewidth": 0.6,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.4,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

COL_W = 3.45   # IEEE column width [in]
TEXT_W = 7.0   # IEEE text width [in]

TRACKED = (5, 10, 15)   # interior nodes scored by the task (nv = 21)


def save(fig, name):
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(FIGS / f"{name}.png")
    plt.close(fig)


def random_programs(n, n_ctrl, seed, trans_std=0.06, rot_std=0.4):
    """n random motion programs: translation and rotation-vector spline offsets."""
    rng = np.random.default_rng(seed)
    trans = trans_std * rng.standard_normal((n, n_ctrl - 1, 3))
    rot = rot_std * rng.standard_normal((n, n_ctrl - 1, 3))
    return trans, rot


def p_start(state):
    return np.asarray(state.q[-3:])
