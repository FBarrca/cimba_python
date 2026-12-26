Selecting a policy and checking its cost
========================================

**Use buffered lookahead if minimizing modeled cost is the sole
criterion.** The selected rule uses three days of buffer and a six-day
rollout. It costs least at the regional release share and fills as many
requests from reusable stock as the baseline, within simulation noise.
When the region receives 85% or 70% of its share, unbuffered lookahead has
the lowest mean cost. Planning over sampled futures instead of one forecast
does not change that ranking: it helps a little when supply is short and
costs a little when it is not.

Choosing settings before testing
--------------------------------

We used ``cb.Optimization.evaluate`` to enumerate 37 configurations.
The candidate buffers were 0.25, 0.75, 1.5, 3, 6 and 12 average days.
Lookahead horizons were three and six days. The menu includes a baseline,
six CFA settings, two DLA settings and twelve combinations. The sampled
lookahead adds 16: buffers of 0, 1.5, 3 and 6 days, both horizons, and
10 or 30 imagined futures per decision. A preliminary
run hit the upper end of a smaller menu, so we expanded it before running
the final evaluation with a new seed.

Each candidate ran on the same 24 synthetic paths at the regional share
(seed 737). Within each family choose the lowest **mean total cost over
21 days**, breaking ties by shorter horizon, smaller buffer, then fewer
futures. For the
six-day combined rule, moving the buffer from 1.5 to three to six days
gave tuning costs of €46,705, €28,502 and €36,182. More buffer eventually
puts too much stock at suppliers. The search finds the best tested settings
within each family, with no global optimality guarantee.

.. code-block:: python

   from tutorial.renault.evaluate import tune, compare, summarize

   frozen, grid = tune()
   outcomes = compare(frozen)  # the regional share, data.SHARE
   rows = summarize(frozen, outcomes)
   for name, row in rows.items():
       print(name, round(row["total"]), round(100 * row["fill"], 2))

With these settings frozen, ``cb.Experiment`` compares the policies on
96 fresh paths (seed 41803). In each replication all rules receive the
same 735 shocks in the same order. The sampled lookahead's imagined
futures come from a separate input, so they never change those shocks.
Reuse the shocks under both reduced allocations without retuning. This
gives 888 tuning and 1,440 evaluation trajectories.

Where the money goes
--------------------

The table gives held-out means in euros per 21 days at the regional share.
The fill column averages each path's fraction of requested units met from
reusable stock, including the opening morning. Columns round independently.

.. list-table::
   :header-rows: 1

   * - Policy
     - Freight
     - Substitutes
     - Depot excess
     - Supplier excess
     - Total
     - Fill
   * - Baseline
     - 21,056
     - 5,164
     - 138,647
     - 186
     - 165,052
     - 74.21%
   * - CFA, b = 3
     - 16,561
     - 5,204
     - 18,909
     - 4,618
     - 45,292
     - 74.01%
   * - DLA, H = 6
     - 12,598
     - 5,465
     - 86,905
     - 1,700
     - 106,668
     - 72.70%
   * - Combined, b = 3, H = 6
     - 11,142
     - 5,198
     - 67
     - 9,798
     - 26,206
     - 74.05%
   * - Sampled, b = 3, H = 6, K = 30
     - 11,528
     - 5,349
     - 166
     - 10,227
     - 27,271
     - 73.29%

The baseline pays 84% of its bill for depot excess: it holds stock at the
depot above the free limit of 211 until a supplier's five-day need is
worth a truck. The combined policy moves empties out earlier and almost
eliminates depot excess. Supplier limits can then fall below the stock
already delivered, so supplier excess rises to €9,798. Both policies
substitute about 325 units on average. Of 1,250.8 mean requested units,
78.6 arrive on the first morning when no policy can serve them from stock.
The combined rule dispatches 22.7 trucks with 65.8 stops, versus 41.2 trucks
and 120.9 stops for the baseline. Most trucks under either rule make three
stops.

Uncertainty in the differences
------------------------------

Subtract the baseline on each matched path. PyCimba's ``Samples.compare``
uses these paired differences. Each interval below uses a Student *t*
critical value with 95 degrees of freedom and a Bonferroni adjustment
for the four contrasts, giving at least 95% nominal family coverage
separately for each outcome and allocation. Negative cost favors the
candidate. Negative fill favors the baseline.

.. list-table::
   :header-rows: 1

   * - Versus baseline
     - Mean cost change (€)
     - Adjusted interval (€)
     - Fill change (points)
     - Adjusted interval (points)
   * - CFA
     - −119,760
     - −123,863 to −115,656
     - −0.20
     - −0.46 to 0.06
   * - DLA
     - −58,384
     - −62,031 to −54,737
     - −1.50
     - −1.83 to −1.18
   * - Combined
     - −138,846
     - −143,680 to −134,013
     - −0.16
     - −0.51 to 0.19
   * - Sampled
     - −137,781
     - −142,471 to −133,092
     - −0.92
     - −1.28 to −0.55

Only the losses of fill under DLA and the sampled lookahead are
distinguishable from zero. These intervals
quantify simulation noise conditional on a fixed plan,
fitted model, error distribution and selected policies. They exclude
uncertainty about the regional share, model fit and choice of period.
They do not test differences between pairs of challengers.

What if the region receives less?
---------------------------------

The share is an estimate. Each cell gives mean cost in euros and reusable
fill with 100%, 85% or 70% of it. Scale each day's release before rounding
down. The region receives 1,274, 1,084 or 893 units respectively. All
other inputs stay fixed.

.. list-table::
   :header-rows: 1

   * - Policy
     - 100%
     - 85%
     - 70%
   * - Baseline
     - 165,052 / 74.21%
     - 45,921 / 68.44%
     - 20,883 / 59.53%
   * - CFA
     - 45,292 / 74.01%
     - 22,377 / 68.25%
     - 18,605 / 61.52%
   * - DLA
     - 106,668 / 72.70%
     - 16,013 / 67.17%
     - 14,963 / 58.77%
   * - Combined
     - 26,206 / 74.05%
     - 18,285 / 67.28%
     - 15,827 / 59.63%
   * - Sampled
     - 27,271 / 73.29%
     - 17,453 / 68.31%
     - 15,394 / 59.43%

Scarcer supply removes the storage bill and hurts service. Once the depot
no longer accumulates excess, the buffer only adds supplier excess, so
unbuffered lookahead becomes cheapest: €16,013 at 85% and €14,963 at 70%.
At 70% the CFA fills most, 1.98 points above the baseline (adjusted
interval 1.60 to 2.37). Costs outside the region are missing, so these
numbers cannot justify withholding releases across the network.

Before a pilot, establish the actual regional allocation, collect time-stamped
requests and receipts, and agree on the minimum acceptable fill. If that
target matters, incorporate it in selection and test again on untouched
periods. This exercise cannot establish company savings or isolate the
forecast's contribution from the change in decision rule.

Does planning over uncertainty help?
------------------------------------

The sampled lookahead scores each candidate on 10 or 30 imagined futures
instead of one rounded forecast. Costs are uneven (€16 for a missing
unit, €85–€170 a night for an excess one), so one might expect sampling
to do the buffer's job. It does not. With no buffer it tunes to €108,528,
against €108,936 for DLA. Sampling only chooses among the same five
candidates, and those are built from the point forecast. Only a buffer
moves stock out of the depot early, so tuning gives the sampled rule the
same three-day buffer as the combined rule. The number of futures barely
matters: €29,439 with 10 and €29,402 with 30 in tuning.

Against the combined rule on the same held-out paths, with unadjusted
paired 95% intervals:

.. list-table::
   :header-rows: 1

   * - Share received
     - Cost change (€)
     - Fill change (points)
   * - 100%
     - +1,065 (637 to 1,493)
     - −0.76 (−0.94 to −0.58)
   * - 85%
     - −832 (−1,384 to −279)
     - +1.03 (0.71 to 1.35)
   * - 70%
     - −433 (−840 to −26)
     - −0.20 (−0.70 to 0.31)

Averaging over futures helps when stock is scarce, where a shortfall on
any imagined path is costly, and loses a little when stock is plentiful.
The planner's futures come from its own model: normal errors around the
fitted forecast, with a spread estimated per plan size from the training
revisions (0.46, 1.24, 2.70 and 4.92 units). The test paths resample
empirical revisions instead. Both are fitted to the same training period,
so the planner's view of uncertainty is better calibrated here than it
would be in operation.

Reproduce the study
-------------------

From a :doc:`source checkout <../../installation>` with the C submodule,
run the following commands. The compact extract is included for offline
use. The first run compiles the model.

.. code-block:: bash

   uv run --extra stats --extra optimize python -m tutorial.renault.evaluate
   uv run --extra plot python -m tutorial.renault.geography
   uv run --extra stats --extra optimize --extra plot --with jupyterlab jupyter lab tutorial/renault.ipynb
   uv run python -m pytest -q tests/test_renault_*.py

The :download:`notebook <../../../tutorial/renault.ipynb>` recomputes
the experiment and compares each saved cost and fill sample. Inspect
:download:`evaluate.py <../../../tutorial/renault/evaluate.py>` or
:download:`download the tuning grid and path results <../../../tutorial/renault/results.json>`.

Next, :doc:`service` adds a fifth policy family and asks what it costs to
require a minimum mean reusable fill.
