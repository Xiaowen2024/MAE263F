"""Command-line entry point for the Homework 3 discrete-elastic-rod model.

Examples:
    python3 Homework3.py
    python3 Homework3.py --straight --duration 1 --plot
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from custom_der import run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate a clamped discrete elastic rod under gravity."
    )
    parser.add_argument("--nodes", type=int, default=50, help="number of rod nodes")
    parser.add_argument("--length", type=float, default=0.2, help="rod length [m]")
    parser.add_argument(
        "--youngs-modulus", type=float, default=1.0e7, help="Young's modulus [Pa]"
    )
    parser.add_argument("--duration", type=float, default=5.0, help="simulation time [s]")
    parser.add_argument("--dt", type=float, default=0.01, help="time-step size [s]")
    parser.add_argument(
        "--natural-radius",
        type=float,
        default=0.02,
        help="natural curvature radius [m] (default: 0.02)",
    )
    parser.add_argument(
        "--straight",
        action="store_true",
        help="start with a straight rod instead of the naturally curved default",
    )
    parser.add_argument("--plot", action="store_true", help="save the final rod shape as a PNG")
    parser.add_argument("--verbose", action="store_true", help="print Newton-solver diagnostics")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.nodes < 3:
        raise ValueError("--nodes must be at least 3")
    if args.length <= 0 or args.youngs_modulus <= 0:
        raise ValueError("--length and --youngs-modulus must be positive")
    if args.duration < 0 or args.dt <= 0:
        raise ValueError("--duration must be non-negative and --dt must be positive")
    if args.natural_radius <= 0 and not args.straight:
        raise ValueError("--natural-radius must be positive unless --straight is supplied")


def save_final_shape(q: np.ndarray, duration: float) -> Path:
    # Import plotting only when it is requested, so a non-plot run only needs NumPy.
    from der_functions import plotrod_simple
    import matplotlib.pyplot as plt

    plotrod_simple(q, duration)
    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "rod_final_shape.png"
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    return output_path


def main() -> None:
    args = parse_args()
    validate_args(args)
    natural_radius = 0.0 if args.straight else args.natural_radius

    q_final = run(
        N=args.nodes,
        L=args.length,
        E=args.youngs_modulus,
        g=np.array([0.0, 0.0, -9.81]),
        natR=natural_radius,
        dt=args.dt,
        totalTime=args.duration,
        verbose=args.verbose,
    )

    tip = q_final[-3:]
    print(f"Completed {args.duration:.3f} s with {args.nodes} nodes.")
    print(f"Final tip position [m]: ({tip[0]:.6e}, {tip[1]:.6e}, {tip[2]:.6e})")
    if args.plot:
        print(f"Saved final shape to {save_final_shape(q_final, args.duration)}")


if __name__ == "__main__":
    main()
