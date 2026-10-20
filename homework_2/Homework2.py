"""Command-line entry point for Homework 2, Part 1 (falling beam)."""

from main_falling_beam_n_nodes import simulate


def main():
    """Run the default falling-beam case without requiring plotting support."""
    nv = 21
    dt = 1e-2
    total_time = 50.0

    _, y_mid, v_mid, _, _ = simulate(
        nv, dt, total_time, plotShapes=False,
    )
    print(f"N = {nv}, dt = {dt:g} s, t = {total_time:g} s")
    print(f"middle-node position: {y_mid[-1]:.6f} m")
    print(f"middle-node velocity: {v_mid[-1]:.6e} m/s")


if __name__ == "__main__":
    main()
