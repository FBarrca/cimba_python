# PyCimba Tutorials

## Run the notebooks

Start with [the first queue](queue.ipynb) or jump to any notebook below.
Each one starts from a clean kernel and includes the outputs of a worked run.
Several chapters share a notebook so you can change one assumption and follow
its effects through the next decision.

Use a [source checkout](../docs/installation.rst#from-a-source-checkout).
The notebooks import models and read data from this repository. Launch
JupyterLab from the repository root and keep the notebooks in `tutorial/`.

```bash
uv run --extra all --with jupyterlab jupyter lab tutorial/queue.ipynb
```

Run the cells in order. Change an input, then rerun the dependent cells.
The first experiment compiles the model. Some notebooks use fewer trials or
a shorter search so you can iterate quickly. The chapter scripts reproduce
the full experiments.

| Chapters | Notebook | Question |
|---|---|---|
| 1 | [queue.ipynb](queue.ipynb) | Why is there a queue when the clerk has time to spare? |
| 2–4 | [resources.ipynb](resources.ipynb) | Who gets the next turn? |
| 5–6 | [flow.ipynb](flow.ipynb) | Where does work pile up? |
| 7 | [forecasts.ipynb](forecasts.ipynb) | Which features of demand change the decision? |
| 8–9 | [live_forecasts.ipynb](live_forecasts.ipynb) | What can the model know when it predicts? |
| 10 | [classification.ipynb](classification.ipynb) | When should a probability change an action? |
| 11 | [optimization.ipynb](optimization.ipynb) | How much is a better setting worth? |
| 12–15 | [plans.ipynb](plans.ipynb) | When should a plant abandon its fixed plan? |
| 16 | [forecast_policy.ipynb](forecast_policy.ipynb) | How much should the plant trust its forecast? |
| 17 | [battery.ipynb](battery.ipynb) | How much wind should we count on? |
| 18–19 | [lookahead.ipynb](lookahead.ipynb) | Can a policy learn to look ahead? |
| 20–22 | [pilot.ipynb](pilot.ipynb) | Would you put this policy in charge? |
| Inventory guides | [inventory.ipynb](inventory.ipynb) | What price would you pay for better service? |
| Retail capstone | [retail.ipynb](retail.ipynb) | From sales records to better orders |
| Logistics capstone | [deliveries.ipynb](deliveries.ipynb) | Preventing afternoon stockouts in retail distribution |
| Automotive logistics | [renault.ipynb](renault.ipynb) | [Which replenishment policy should the depot use?](../docs/case_studies/renault/index.rst) |

## Optional capstone · From sales records to better orders

A shop sold three units because it had only three. How would you judge
a buyer who put 73 on the shelf that week? The [capstone](../docs/tutorial/retail/index.rst)
uses one PyCimba shop and a [synthetic ledger](data/retail.csv) inspired by
the [Bit Bros retail case](https://bitbros.consulting/case-studies/online-retail-ordering/).

Open [retail.ipynb](retail.ipynb) and make a prediction before the third
section. The notebook imports [retail.py](retail.py). The three chapters quote
the same file directly. To run everything in a terminal, use
`uv run --extra highs --extra optimize --extra stats python -m tutorial.retail`.
Append a chapter name to run just that section.

| Chapter | Argument | Experiment |
|---|---|---|
| [1. What did customers really want?](../docs/tutorial/retail/history.rst) | `history` | Replay orders and fit demand when the shop sells out. |
| [2. Would another buying rule have worked?](../docs/tutorial/retail/replay.rst) | `replay` | Change the buyer and inspect one reconstructed year. |
| [3. How much should we trust the answer?](../docs/tutorial/retail/decision.rst) | `decision` | Check 100 new ledgers and compare rules under two demand assumptions. |

On the full run or the last chapter, add `--searches` to vary the
optimizer seed or `--hindsight` to measure regret on 64 years with
the [inventory benchmark](../docs/guides/inventory_benchmark.rst).

## Optional capstone · Retail logistics

The [case study](../docs/tutorial/deliveries.rst) tests which products
to check before the afternoon rush using [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K).
Run [stockouts.sql](stockouts.sql) in DuckDB alongside the two Parquet files.
A separate simulation compares earlier orders with adding a thirteenth truck.

Open [deliveries.ipynb](deliveries.ipynb) to follow along, or run
`uv run --extra highs python -m tutorial.deliveries`. The model, the lookahead
and the experiments are all in [deliveries.py](deliveries.py). Append a name to
run one experiment.

| Experiment | Question |
|---|---|
| `tune` | How far should a truck look ahead, and with how much buffer? |
| `compare` | Does the tuned buffer hold up on new weeks, and do odds beat it? |
| `slack` | What is the break-even price of another truck under each replenishment policy? |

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
- `policy_comparison.py` compares four inventory policies in one experiment.
  It prints per-point means and paired differences with standard errors.
  Add `--intervals` with `pycimba[stats]` for Student's t intervals.
- `policy_optimization.py` tunes policies and wraps a derived cost array in
  `cb.Samples` to compare the winners on fresh trials. It uses `pycimba[optimize]`.
- [Inventory replenishment with demand forecasts](forecasting.py)
  uses statsmodels to compare three replenishment rules on the point
  forecast and on 100,000 sampled months. It shows how the confidence
  interval for mean cost narrows with more replications.
- [Dispatching two vans](dispatch_forecast.py) compares a fixed assignment
  with two rules for the first van back. Each prediction uses the actual
  departure time and each trip keeps its own error.
- [Updating a replenishment forecast](rolling_forecast.py) trains a
  random forest with skforecast and passes `forecaster.estimator` to
  `inputs.sklearn`. Each worker forecasts tomorrow's orders
  from the two latest observations in its own trial.
- [Accepting rush jobs](rush_orders.py) checks a classifier and compares
  admission thresholds. Refused customers leave, changing the queue and
  the risks for later customers.

## Sequential decision analytics

- `plan_or_policy.py` compares the best of all fixed plans with a one-line rule, in the
  warehouse of `forecasting.py` (chapter 12).
- `bottling.py` tunes a production plan on averages and shows what it costs
  once orders, line stops and demand vary (chapter 13).
- `bottling_policies.py` compares that plan with a rule that reacts to stock,
  tunes both and prices faster changeovers (chapters 14 and 15).
  `--service-level` compares a service target with a price for lost sales.
- `bottling_forecast.py` forecasts each drink with a scikit-learn regression and
  tunes how far the policy trusts it (chapter 16). `--tune` repeats the searches.
  `--checks` tests the data and the accuracy of the forecast.
- [Operating a battery](wind_battery.py) solves a Pyomo problem every simulated
  hour with `@cb.solvers.highs` and tunes the policy with `cb.Optimization`
  (chapter 17). It uses `pycimba[highs,optimize]`.
- `bottling_lookahead.py` imagines several weeks before each decision (chapter 18).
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
- `bottling_value.py` trains a network on those simulations (chapter 19).
  `--scoreboard` compares every policy on the same quarters.
- `bottling_stress.py` tests every policy with a changed plant and broken data
  (chapters 20 and 21). `--bad-quarters` compares the worst 10% of quarters, and
  `--pilot` plans a trial in the real plant (chapter 22).

## Run the scripts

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
uv run python -m tutorial.policy_comparison --intervals
uv run python -m tutorial.policy_optimization
uv run python -m tutorial.forecasting
uv run --extra sklearn python -m tutorial.bottling_forecast
uv run --extra sklearn python -m tutorial.bottling_lookahead
uv run --extra sklearn python -m tutorial.bottling_value
uv run --extra sklearn python -m tutorial.bottling_stress
uv run --extra sklearn python -m tutorial.dispatch_forecast
uv run --extra sklearn python -m tutorial.rolling_forecast
uv run --extra sklearn python -m tutorial.rush_orders
uv run --extra highs python -m tutorial.wind_battery
uv run --extra highs python -m tutorial.inventory_benchmark
uv run --extra highs --extra plot python -m tutorial.inventory_frontier --plot frontier.svg
```
