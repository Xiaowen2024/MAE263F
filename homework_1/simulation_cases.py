"""Run the Homework 1 multiple-choice simulation cases."""

from dataclasses import dataclass

import numpy as np

from functions import simulate


@dataclass
class Params:
    m: np.ndarray
    k: np.ndarray
    b: np.ndarray
    g: float
    dt: float
    eps: float = 1e-8


def make_params(m, k, b, dt, g=9.8):
    """Convert the question's 1..N lists to the code's padded 0..N arrays."""
    return Params(
        m=np.asarray([0, *m], dtype=float),
        k=np.asarray([0, *k], dtype=float),
        b=np.asarray([0, *b], dtype=float),
        g=float(g),
        dt=float(dt),
    )


def run(params, total_time, implicit=True):
    node_count = params.m.size
    initial_x = np.zeros(node_count)
    initial_u = np.zeros(node_count)
    return simulate(
        params,
        total_time,
        params.eps,
        initial_x,
        initial_u,
        implicit,
    )


def main():
    # Part A: free fall
    _, x1, _ = run(make_params([1], [0], [0], dt=1e-3), 1.0)
    q1 = x1[-1, 1]

    _, x2, _ = run(
        make_params([1, 2, 3], [0, 0, 0], [0, 0, 0], dt=1e-3),
        2.0,
    )
    q2 = x2[-1, 3]

    # Part B: terminal velocity
    _, _, u3 = run(make_params([1], [0], [2], dt=0.01), 20.0)
    q3 = u3[-1, 1]

    _, _, u4 = run(make_params([1, 1], [0, 0], [2, 2], dt=0.01), 20.0)
    q4 = u4[-1, 2]

    # Part C: static equilibrium
    _, x5, _ = run(make_params([1], [10], [1], dt=0.01), 50.0)
    q5 = x5[-1, 1]

    _, x6, _ = run(
        make_params([1] * 5, [10] * 5, [5] * 5, dt=0.01),
        100.0,
    )
    q6 = x6[-1, 5]

    _, x7, _ = run(
        make_params([1, 2, 3], [10, 20, 30], [5, 10, 15], dt=0.01),
        100.0,
    )
    q7 = x7[-1, 3]

    # Part D: implicit Euler artificial damping
    p8 = make_params([1], [1], [0], dt=0.1)
    t8, x8, _ = run(p8, 100.0)
    q8 = x8[-1, 1]
    amp8 = np.max(np.abs(x8[t8 >= 90, 1] - 9.8))

    p9 = make_params([1], [1], [0], dt=0.01)
    t9, x9, _ = run(p9, 100.0)
    amp9 = np.max(np.abs(x9[t9 >= 90, 1] - 9.8))

    # Part E: forward Euler
    p10 = make_params([1], [1], [0], dt=0.1)
    t10, x10, _ = run(p10, 100.0, implicit=False)
    early_amp = np.max(np.abs(x10[t10 <= 10, 1] - 9.8))
    late_amp = np.max(np.abs(x10[t10 >= 90, 1] - 9.8))

    p11 = make_params([1], [1], [0], dt=0.1)
    _, x11, _ = run(p11, 10.0, implicit=False)
    q11 = np.max(x11[:, 1])

    print("Homework 1 simulation answers")
    print(f"1. x1(1 s)   = {q1:.6f} m -> (c) 4.9 m")
    print(f"2. x3(2 s)   = {q2:.6f} m -> (b) 19.6 m")
    print(f"3. u1(20 s)  = {q3:.6f} m/s -> (b) 4.9 m/s")
    print(f"4. u2(20 s)  = {q4:.6f} m/s -> (d) 14.7 m/s")
    print(f"5. x1(50 s)  = {q5:.6f} m -> (a) 0.98 m")
    print(f"6. x5(100 s) = {q6:.6f} m -> (c) 14.7 m")
    print(f"7. x3(100 s) = {q7:.6f} m -> (b) 9.31 m")
    print(f"8. x1(100 s) = {q8:.6f} m -> (b) 9.8 m")
    print(
        "9. last-10-s amplitude: "
        f"dt=0.1: {amp8:.6f} m, dt=0.01: {amp9:.6f} m "
        "-> (a) larger for smaller dt"
    )
    print(
        "10. deviation amplitude: "
        f"first 10 s: {early_amp:.6f} m, last 10 s: {late_amp:.6f} m "
        "-> (a) growing oscillation"
    )
    print(f"11. max x1 on [0, 10] s = {q11:.6f} m -> (d) 25.5 m")


if __name__ == "__main__":
    main()
