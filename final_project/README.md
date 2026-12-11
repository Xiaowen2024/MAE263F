# Final project: Do learned corrections improve 3D cable control?

A differentiable 3D discrete elastic rod (DER) solver in JAX, used to compare a
calibrated physics-only cable model with a hybrid (physics + learned energy)
model on the same gripper-planning tasks, with DisMech as the reference
simulator. Final report: `../final_report/`; midterm report: `../midterm_report/`.

## Requirements

* Main environment: Python 3.11, `jax`/`jaxlib` 0.4.x (CPU), NumPy, SciPy,
  Matplotlib, pytest. `tests/` and `experiments/verify_hw3.py` also import
  `../homework_3` as an independent reference implementation.
* Reference simulator: [dismech-python](https://github.com/StructuresComp/dismech-python)
  at commit `3d83a30`, in its own Python 3.13 environment (it requires ≥ 3.13):

  ```bash
  git clone https://github.com/StructuresComp/dismech-python external/dismech-python
  git -C external/dismech-python checkout 3d83a30
  conda create -p ~/.conda-envs/dismech -c conda-forge python=3.13 numpy scipy numba \
        matplotlib sympy plotly ipython
  ~/.conda-envs/dismech/bin/python -m pip install --no-deps -e external/dismech-python
  ```

  `external/` is not tracked. The JAX side calls DisMech through files
  (`experiments/dismech_bridge.py`); set `DISMECH_PY` if the interpreter lives
  elsewhere. DisMech results are cached in `results/dismech/` by a hash of the input.

## Package `cable_twin/`

| Module | Contents |
|---|---|
| `geometry.py` | DOF layout `q = [x0, θ0, x1, …]`, initial shapes, reference lengths, lumped mass |
| `frame_util.py` | tangents, parallel transport, reference/material frames, reference twist, curvature |
| `elastics.py` | stretch / bend / twist energies (+ optional quartic bending, + learned term), forces and Hessians by autodiff |
| `rod.py` | `RodState` (changes each step) and `RodParams` (differentiable parameters, incl. network weights) |
| `stepper.py` | implicit Euler + safeguarded Newton; adjoint (implicit-function) gradient of each step |
| `boundary.py` | clamp and gripper boundary conditions: gripper pose `(p, R)` → prescribed DOFs |
| `sim.py` | `lax.scan` rollouts |
| `scenario.py` | the benchmark scene (settled hanging loop), B-spline motion programs |
| `learned.py` | hybrid model: learned energy density φ_w(curvature², twist²), MLP weights; its value and slope at zero strain are removed, so EI and GJ stay the small-strain stiffnesses and φ_w = O(strain⁴) |

## Tests

```bash
cd final_project
python -m pytest -q          # ~5 min, mostly JIT compilation
```

## Reference conditions

`calibrate.CONDITIONS`: `matched` / `mismatch` use this solver as the reference
(midterm); `dm_matched`, `dm_mismatch` use DisMech at the model's Δt = 10 ms;
`dm_matched_fine`, `dm_mismatch_fine` run DisMech at Δt/4 (time-converged
reference). *mismatch* adds the quartic bending term (κ_c = 15 1/m).
The report uses the four `dm_*` conditions. The `hybrid_`/`bench_` results of
the own-solver conditions `matched`/`mismatch` were made with an earlier form of
the learned term (value shift only) and are not used in the report.

DisMech adapter (`dismech_ref.py`, run by `dismech_bridge.py` in the DisMech
environment): on the rare step where DisMech's Newton reaches its iteration
limit, the step is redone as two half steps (at most 3 levels); each output
records the count in `n_split`.

## Reproducing the final report

Run from `final_project/experiments/` (each script writes to `../results/`).
`run_chain.sh <cond>` runs calibrate → hybrid → plan for one condition.

| Script | Output | Report |
|---|---|---|
| `fig_schematic.py` | `figures/schematic` | Fig. 1 |
| `verify_hw3.py`, `verify_cantilever.py`, `verify_analytic.py`, `verify_convergence.py` | `verify_*` | Table I (midterm checks) |
| `verify_dismech.py` (after the `dm_*` data exist) | `verify_dismech.json`, `figures/verify_dismech` | Table I, Fig. 2 |
| `calibrate.py <cond>` | `calibrate_<cond>.json` | Table II, baseline |
| `hybrid.py <cond>` (after `calibrate.py`) | `hybrid_<cond>.json\|npz` | Table II, hybrid; learned laws |
| `strain_range.py <cond>` | `strain_range_<cond>.json` | strain range of the training data |
| `plan.py <cond>` / `plan.py <cond> --ood` (after `hybrid.py`) | `bench_<cond>[_ood].json` | Table III, Fig. 4 |
| `make_figures.py hybrid:<cond> benchmark:<cond>` | `figures/hybrid_<cond>`, `figures/benchmark_<cond>` | Figs. 3, 4 |
| `replay_viz.py <cond> [task]` | `figures/replay_<cond>.pdf\|gif` | Fig. 5, animation |
| `export_dataset.py <cond> ...` | `dataset/<cond>.npz` | released dataset |
| `timing.py` | `timing.json` | rollout and gradient cost |
| `final_numbers.py` | `../final_report/numbers.tex`, `../final_report/figures/` | every number and table row |

Build: `cd ../final_report && tectonic -X compile FinalReport.tex`.

The midterm's scripts and outputs (`plan_mismatch.json`, `report_numbers.py`
→ `../midterm_report/numbers.tex`) are unchanged.

## Dataset

`results/dataset/<cond>.npz`: scene and true parameters (`cfg_json`), the
observed rest state, gripper commands `P`, `Rv` (n, 150, 3) and reference node
positions `X` (n, 150, 21, 3) for the 6 training, 4 held-out and 14 benchmark
target programs, with a `split` label per row. See `export_dataset.py`.
