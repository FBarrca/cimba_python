# PyCimba Tutorials

The first six chapters follow the upstream C tutorial. The remaining
chapters cover optimization and forecasting with Python.

- `hello.py` prints the PyCimba version and the bundled Cimba engine version.
- `tut_1_1.py` through `tut_1_7.py` follow the M/M/1 queue tutorial from first
  model to parallel parameter sweep. The last two print standard errors.
  For Student's t intervals, install `pycimba[stats]` and pass `--intervals`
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
  stationary bootstrap of demand and independent lead-time draws. Both
  sampling functions live in the tutorial and bind through `inputs.generated`.
- `input_scenarios.py` pairs work by job ID, replays a realization and compares
  a fixed trace, a plain sampling function, a native distribution and a forecast. `job_correlation` checks
  dependence on the recorded jobs with NumPy. Run with `--fitting` to
  include the external SciPy and statsmodels examples.
- `policy_comparison.py` compares four inventory policies in one experiment.
  It prints per-point means and paired differences with standard errors.
  Add `--intervals` with `pycimba[stats]` for Student's t intervals.
- `policy_optimization.py` tunes policies and wraps a derived cost array in
  `cb.Samples` to compare the winners on fresh trials. It uses `pycimba[optimize]`.
- [Inventory replenishment with demand forecasts](forecasting.py)
  uses statsmodels to compare three replenishment rules on the point
  forecast and on 100,000 sampled months. It shows how the confidence
  interval for mean cost narrows with more replications.
- [Vehicle positioning with joint demand forecasts](joint_forecasting.py)
  compares joint and independent demand sampling for two depots over
  10,000 months per experiment.
- [Dispatch order and delivery times](dispatch_forecast.py) fits a
  scikit-learn regression, binds it with `inputs.sklearn` and compares two routes
  using the van's actual departure time for each prediction.
- [Updating a replenishment forecast](rolling_forecast.py) trains a
  random forest with skforecast and passes `forecaster.estimator` to
  `inputs.sklearn`. Each worker forecasts tomorrow's orders
  from the two latest observations in its own trial.
- [Accepting rush jobs](rush_orders.py) trains a scikit-learn classifier
  pipeline on past jobs, checks its class probabilities, then compares
  acceptance thresholds and replays a recorded day.
- [Forecasting afternoon parcel volume](parcel_forecast.py) trains a
  scikit-learn regressor and samples forecast errors to compare staffing rules.
- [Classifying delivery attempts](delivery_classifier.py) samples outcomes
  from a scikit-learn classifier to compare van departure times.
- [Production planning](production_planning.py) solves a Pyomo problem every
  simulated morning with `cb.Solver` and tunes its safety margin with
  `cb.Optimization`. It uses `pycimba[highs,optimize]`.

Chapters 8 to 14 use SciPy for 95% Student's t confidence
intervals on mean costs and paired differences. The development
environment includes both SciPy and statsmodels. Chapters 10 to 14 also use
the `sklearn` extra for training and inference.

Run from the repository root, for example:

```bash
uv run python tutorial/tut_1_7.py -n 10 -d 1000000 -w 1000 -t
uv run python tutorial/tut_5_1.py
uv run python -m tutorial.input_scenarios
uv run python -m tutorial.policy_comparison --intervals
uv run python -m tutorial.policy_optimization
uv run python -m tutorial.forecasting
uv run python -m tutorial.joint_forecasting
uv run --extra sklearn python -m tutorial.dispatch_forecast
uv run --extra sklearn python -m tutorial.rolling_forecast
uv run --extra sklearn python -m tutorial.rush_orders
uv run --extra sklearn python -m tutorial.parcel_forecast
uv run --extra sklearn python -m tutorial.delivery_classifier
uv run --extra highs python -m tutorial.production_planning
```
