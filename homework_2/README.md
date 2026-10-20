# MAE 263F - Homework 2

This directory contains the two discrete-elastic-beam simulators used for
Homework 2. Both use implicit Euler time stepping and Newton's method.

## Requirements

- Python 3
- NumPy
- Matplotlib is optional: it is needed only to display and save plots.

Install the packages, if needed:

```bash
python3 -m pip install numpy matplotlib
```

## Run the simulators

From this directory:

```bash
python3 Homework2.py
```

runs Part 1, the falling beam in a viscous fluid. Change the parameters in
the `__main__` block, or call `simulate(...)` with `visc` and `R_all`, for a
particular homework case.

```bash
python3 beam_bending.py
```

runs Part 2, the simply supported tubular beam with the default example
parameters. If Matplotlib is installed, it also writes plots of the final
shape and the lowest nodal position versus time.

From the repository root, prefix either command with `homework_2/`.

## Run the Part 2 checks

```bash
python3 test_beam_bending.py
```

These checks verify the supplied geometry/material values, load-node
indexing, boundary conditions, zero-load behavior, and small-load agreement
with Euler--Bernoulli theory.

## Files

- `Homework2.py`: Part 1 falling-beam simulator. The optional arguments
  `visc` and `R_all` make viscosity and uniform sphere radius easy to change.
- `beam_bending.py`: Part 2 simply supported beam simulator. Its `main()`
  function provides a direct command-line entry point.
- `test_beam_bending.py`: Automated checks for Part 2.
- `README.md`: Setup, execution, and file descriptions.
- `../appendix/`: Gradient and Hessian helpers used by both simulators for
  bending and stretching energies.
