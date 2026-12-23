# PyCimba Tutorials

The scripts belong to the two sections of the tutorial. **Cimba concepts** teaches
the library, and its first six chapters follow the upstream C tutorial.
**Sequential decision analytics** (chapters 15 to 25) uses it to choose policies,
mostly for one bottling plant.

## Optional capstone · From sales records to better orders

A shop sold three units because it had only three. How would you judge
a buyer who put 73 on the shelf that week? The [capstone](../docs/tutorial/retail/index.rst)
uses one PyCimba shop and a [synthetic ledger](data/retail.csv) inspired by
the [Bit Bros retail case](https://bitbros.consulting/case-studies/online-retail-ordering/).

| Chapter | Script | Experiment |
|---|---|---|
| [1. What did customers really want?](../docs/tutorial/retail/history.rst) | [retail_history.py](retail_history.py) | Replay orders and fit demand when the shop sells out. |
| [2. Would another buying rule have worked?](../docs/tutorial/retail/replay.rst) | [retail_replay.py](retail_replay.py) | Change the buyer and inspect one reconstructed year. |
| [3. How much should we trust the answer?](../docs/tutorial/retail/decision.rst) | [retail_decision.py](retail_decision.py) | Check 100 new ledgers and compare rules under two demand assumptions. |

Run each script from the repository root. The chapters quote the Python
files directly. Save the last command until you've made a prediction.

```bash
uv run --extra highs --extra stats python -m tutorial.retail_history
uv run --extra highs --extra stats python -m tutorial.retail_replay
uv run --extra highs --extra optimize --extra stats python -m tutorial.retail_decision
```

[retail_policy.py](retail_policy.py) supplies the buying rule, grid and
optimizer. Add `--searches` to the last command to vary the search seed,
or `--hindsight` to measure regret on 64 years using the
[inventory benchmark](../docs/guides/inventory_benchmark.rst).
The replay command also accepts `--reveal` to run the final chapter.

## Standalone example · The newsvendor problem

[Compare orders](../docs/tutorial/newsvendor.rst) with
[retail_order.py](retail_order.py). Sweep stock levels for one day,
then combine two products on one invoice with a supplier minimum.

```bash
uv run --extra stats python -m tutorial.retail_order
```

## Cimba concepts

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

## Sequential decision analytics

- `plan_or_policy.py` compares the best of all fixed plans with a one-line rule, in the
  warehouse of `forecasting.py` (chapter 15).
- `bottling.py` tunes a production plan on averages and shows what it costs
  once orders, line stops and demand vary (chapter 16).
- `bottling_policies.py` compares that plan with a rule that reacts to stock,
  tunes both and prices faster changeovers (chapters 17 and 18).
  `--service-level` compares a service target with a price for lost sales.
- `bottling_forecast.py` forecasts each drink with a scikit-learn regression and
  tunes how far the policy trusts it (chapter 19). `--tune` repeats the searches.
  `--checks` tests the data and the accuracy of the forecast.
- [Operating a battery](wind_battery.py) solves a Pyomo problem every simulated
  hour with `@cb.solvers.highs` and tunes the policy with `cb.Optimization`
  (chapter 20). It uses `pycimba[highs,optimize]`.
- `bottling_lookahead.py` imagines several weeks before each decision (chapter 21).
- [Inventory policy benchmark](inventory_benchmark.py) compares min/max,
  rolling and buffered MILPs, and stochastic lookahead on the same simulated
  years. It solves each year in hindsight by dynamic programming and reports
  regret with paired confidence intervals. The
  [guide](../docs/guides/inventory_benchmark.rst) explains the results.
  It uses `pycimba[highs,stats]`.
- [Stock and service](inventory_frontier.py) retunes the benchmark at five
  lost-sale prices and measures the cost of a 98% mean fill requirement.
  The [guide](../docs/guides/inventory_frontier.rst) shows how to read the
  confidence intervals. Add the `plot` extra for the optional chart.
- `bottling_value.py` trains a network on those simulations (chapter 22).
  `--scoreboard` compares every policy on the same quarters.
- `bottling_stress.py` tests every policy with a changed plant and broken data
  (chapters 23 and 24). `--bad-quarters` compares the worst 10% of quarters, and
  `--pilot` plans a trial in the real plant (chapter 25).

## Running them

The forecasting examples use SciPy for 95% Student's t confidence
intervals on mean costs and paired differences. The development
environment includes both SciPy and statsmodels. Scripts run with
`--extra sklearn` below also use that extra for training and inference.

Run from the repository root, for example:

```bash
uv run python tutorial/tut_1_7.py -n 10 -d 1000000 -w 1000 -t
uv run python tutorial/tut_5_1.py
uv run python -m tutorial.plan_or_policy
uv run python -m tutorial.bottling
uv run python -m tutorial.bottling_policies
uv run python -m tutorial.input_scenarios
uv run python -m tutorial.policy_comparison --intervals
uv run python -m tutorial.policy_optimization
uv run python -m tutorial.forecasting
uv run python -m tutorial.joint_forecasting
uv run --extra sklearn python -m tutorial.bottling_forecast
uv run --extra sklearn python -m tutorial.bottling_lookahead
uv run --extra sklearn python -m tutorial.bottling_value
uv run --extra sklearn python -m tutorial.bottling_stress
uv run --extra sklearn python -m tutorial.dispatch_forecast
uv run --extra sklearn python -m tutorial.rolling_forecast
uv run --extra sklearn python -m tutorial.rush_orders
uv run --extra sklearn python -m tutorial.parcel_forecast
uv run --extra sklearn python -m tutorial.delivery_classifier
uv run --extra highs python -m tutorial.wind_battery
uv run --extra highs python -m tutorial.inventory_benchmark
uv run --extra highs --extra plot python -m tutorial.inventory_frontier --plot frontier.svg
```
