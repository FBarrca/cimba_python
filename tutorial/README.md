# Cimba Python Tutorials

This directory follows the upstream C tutorial sequence using the model,
input source, experiment, and result APIs. Each script is a standalone model.

The file names intentionally match the upstream C tutorial sequence:

- `hello.py` verifies the Python wrapper and native Cimba version.
- `tut_1_1.py` through `tut_1_7.py` follow the M/M/1 queue tutorial from first
  model to parallel parameter sweep. The last two print standard errors.
  For Student's t intervals, install `cimba[stats]` and pass `--intervals`
  to `tut_1_7.py`.
- `tut_2_1.py`, `tut_3_1.py`, and `tut_4_1.py` contain the resource-preemption,
  amusement-park, and harbor models.
- `tut_4_0.py` is the empty harbor-model template.
- `tut_4_2.py` compares two harbor capacities with common seeds and reports
  the paired change and its standard error.
- `tut_5_1.py` is a three-station manufacturing-line tutorial model with
  dynamic parts, station handoffs, cycle-time, wait-time, utilization, and
  process-graph outputs.
- `multi_echelon_inventory.py` drives a six-node network with a joint
  stationary bootstrap of demand and an independent lead-time bootstrap.
- `input_scenarios.py` pairs work by job ID, replays a realization and compares
  recorded, resampled, native and forecast demand. `job_correlation` checks
  dependence on the recorded jobs with NumPy. Run with `--fitting` to
  include the external SciPy and statsmodels examples.
- `policy_comparison.py` compares four inventory policies in one experiment.
  It prints per-point means and paired differences with standard errors.
  Add `--intervals` with `cimba[stats]` for Student's t intervals.
- `policy_optimization.py` tunes policies and wraps a derived cost array in
  `cb.Samples` to compare the winners on fresh trials. It uses `cimba[optimize]`.
- [`forecasting.py`](forecasting.py) fits a forecast with statsmodels
  and runs a Monte Carlo experiment. How often do two packers get every
  order on the 10:00 truck? Try the same mornings with a third packer.

Run from the repository root, for example:

```bash
uv run python tutorial/tut_1_7.py -n 10 -d 1000000 -w 1000 -t
uv run python tutorial/tut_5_1.py
uv run python -m tutorial.input_scenarios
uv run python -m tutorial.policy_comparison --intervals
uv run python -m tutorial.policy_optimization
uv run python -m tutorial.forecasting
```
