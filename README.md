# MAE 263F: Mechanics of Flexible Structures and Soft Robots (Fall 2026)

Xiaowen Yuan, UCLA.

## Final project: Do learned corrections improve 3D cable control?

| Document | File |
|---|---|
| Proposal | [`Proposal.pdf`](Proposal.pdf) |
| Midterm report | [`midterm_report/MidtermReport.pdf`](midterm_report/MidtermReport.pdf) |
| Final report | [`final_report/FinalReport.pdf`](final_report/FinalReport.pdf) |
| Final presentation | [`final_report/Presentation.pdf`](final_report/Presentation.pdf) |

The code is in [`final_project/`](final_project/): a differentiable 3D discrete
elastic rod solver in JAX (`cable_twin/`), the experiment scripts
(`experiments/`), unit tests (`tests/`) and the results behind every figure
and number in the reports (`results/`).

### How to run

Full instructions, including the DisMech reference simulator setup and the
script that produces each figure and table, are in
[`final_project/README.md`](final_project/README.md). In short:

```bash
# main environment: Python 3.11, jax/jaxlib 0.4.x (CPU), numpy, scipy, matplotlib, pytest
cd final_project
python -m pytest -q                    # unit tests (~5 min, mostly JIT compilation)

cd experiments
python calibrate.py dm_mismatch        # fit the physics-only baseline
python hybrid.py dm_mismatch           # fit the hybrid (baseline + learned energy)
python plan.py dm_mismatch             # paired planning benchmark, replayed in DisMech
python final_numbers.py                # regenerate every number and figure of the final report

cd ../../final_report
tectonic -X compile FinalReport.tex    # build the report
```

The `dm_*` conditions need DisMech (dismech-python, commit `3d83a30`) in its
own Python 3.13 environment; see `final_project/README.md`.

## Homework

| Folder | Topic |
|---|---|
| [`homework_1/`](homework_1/) | Homework 1 simulator |
| [`homework_2/`](homework_2/) | Beam simulators |
| [`homework_3/`](homework_3/) | Discrete elastic rod simulation |
