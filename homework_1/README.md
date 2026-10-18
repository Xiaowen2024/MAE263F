# MAE 263F - Homework 1

This directory contains a one-dimensional mass-spring-damper simulator with
implicit Euler and forward Euler time integration. It also includes the
provided numerical checks and the simulation cases used to answer the
homework questions.

## Requirements

- Python 3
- NumPy

Install NumPy if it is not already available:

```bash
python3 -m pip install numpy
```

## Run the homework

From this directory, run:

```bash
python3 Homework1.py
```

This single command runs all homework simulation cases and prints their
computed values and corresponding multiple-choice selections.

From the repository root, the equivalent command is:

```bash
python3 homework_1/Homework1.py
```

## Run the tests

From this directory, run:

```bash
python3 test_functions.py
```

The tests check the spring and damper functions, residual/Jacobian assembly,
Newton convergence, and one-step implicit and explicit Euler results.

## Files

- `Homework1.py`: Main entry point. Runs the homework cases with one command.
- `functions.py`: Spring and damper calculations, residual/Jacobian assembly,
  implicit and explicit Euler steps, and the time-stepping simulator.
- `simulation_cases.py`: Parameter definitions and execution of the homework
  simulation cases.
- `test_functions.py`: Numerical tests supplied by the assignment, plus the
  explicit-damper check.
- `README.md`: Setup, execution, testing, and file descriptions.
