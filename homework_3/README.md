# MAE 263F — Homework 3

This directory implements a clamped discrete elastic rod (DER) that deforms
under gravity. The model uses implicit Euler time integration and Newton's
method, with stretching, bending, and twisting elastic energies.

## Requirements

- Python 3.9 or later
- NumPy
- Matplotlib (only required to create a plot)

Install the dependencies if needed:

```bash
python3 -m pip install numpy matplotlib
```

## Run

From this directory, run the naturally curved default case:

```bash
python3 Homework3.py
```

From the repository root, use:

```bash
python3 homework_3/Homework3.py
```

Useful options:

```bash
# Straight initial rod, a short simulation, and a final-shape image
python3 Homework3.py --straight --duration 1 --plot

# Change the discretization and time step
python3 Homework3.py --nodes 75 --dt 0.005
```

Run `python3 Homework3.py --help` to see all options. With `--plot`, the
final shape is written to `output/rod_final_shape.png`.

## Files

- `Homework3.py`: Command-line entry point and simulation parameters.
- `custom_der.py`: DER setup, implicit-Euler/Newton time stepping, and solver.
- `der_functions.py`: Frame transport and stretching, bending, twisting, and
  plotting helpers.
- `main_discrete_elastic_rods.py`: Original full DER reference script, which
  displays intermediate plots during its simulation.
- `../appendix/`: Gradient, Hessian, curvature, and rotation helpers used by
  the elastic-force calculations.
