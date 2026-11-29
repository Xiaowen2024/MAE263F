# Final project: Do learned corrections improve 3D cable control?

A differentiable 3D discrete elastic rod (DER) solver in JAX, used to compare a
calibrated physics-only cable model with a hybrid (physics + learned) model on
the same gripper-planning tasks. Midterm report: `../midterm_report/`.

## Requirements

Python 3.11, `jax`/`jaxlib` 0.4.x (CPU), NumPy, SciPy, Matplotlib, pytest.
`tests/` and `experiments/verify_hw3.py` also import `../homework_3` as an
independent reference implementation.

## Package `cable_twin/`

| Module | Contents |
|---|---|
| `geometry.py` | DOF layout `q = [x0, θ0, x1, …]`, initial shapes, reference lengths, lumped mass |
| `frame_util.py` | tangents, parallel transport, reference/material frames, reference twist, curvature |
| `elastics.py` | stretch / bend / twist energies (+ optional quartic bending), forces and Hessians by autodiff |
| `rod.py` | `RodState` (changes each step) and `RodParams` (differentiable parameters) |
| `stepper.py` | implicit Euler + safeguarded Newton; adjoint (implicit-function) gradient of each step |
| `boundary.py` | clamp and gripper boundary conditions: gripper pose `(p, R)` → prescribed DOFs |
| `sim.py` | `lax.scan` rollouts |
| `scenario.py` | the benchmark scene (settled hanging loop), B-spline motion programs |

## Tests

```bash
cd final_project
python -m pytest -q          # ~5 min, mostly JIT compilation
```

## Reproducing the report

Run from `final_project/experiments/` (each script writes to `../results/`):

| Script | Output | Report |
|---|---|---|
| `fig_schematic.py` | `figures/schematic` | Fig. 1 |
| `verify_hw3.py` | `verify_hw3.npz`, `figures/verify_hw3` | V1, against Homework 3 |
| `verify_cantilever.py` | `verify_cantilever.npz`, `figures/verify_cantilever` | V2, beam theory / elastica |
| `verify_analytic.py` | `verify_analytic.json` | axial, torsion, gradient check table |
| `verify_convergence.py` | `verify_convergence.npz`, `figures/verify_convergence` | Δt and N convergence |
| `calibrate.py matched` / `calibrate.py mismatch` | `calibrate_*.json`, `reference_*.npz` | calibration table and figure |
| `plan.py` (after `calibrate.py mismatch`) | `plan_mismatch.json` | planning figure |
| `timing.py` | `timing.json` | rollout and gradient cost |
| `make_figures.py` | `figures/rollout`, `figures/calibration`, `figures/planning` | result figures |
| `report_numbers.py` | `../midterm_report/numbers.tex` | every number quoted in the text |
