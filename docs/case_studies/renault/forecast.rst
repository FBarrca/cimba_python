3. Does a better forecast improve dispatch?
===========================================

On July 13, supplier 5594513 expected to need ten containers on July 22
and five on July 23. The next plan changed those quantities to two and
ten. Sending the earlier quantities could leave eight extra containers
on site overnight. Whether that matters depends on the supplier's storage
allowance and what else the dispatcher needs to ship.

The **forecast target** is the quantity in the next planning file. These
files contain no record of how many containers the supplier ultimately used.
We can test dispatch decisions against a revised plan. Measuring errors
against consumption would require a separate log of withdrawals.

Fit one revision, test on the next
----------------------------------

Put yourself at the July 13 planning cutoff. Match the July 12 and July 13
requirements by supplier and date. Exclude July 15 because the first truck
arrives after that morning's requirement. Exclude the depot row because it
describes releases. This leaves 35 suppliers and 18 dates, or 630 pairs.

We have one revision for fitting and one for evaluation. All 630 pairs
share the same planning cycle. Randomly splitting these rows would put
parts of the same revision on both sides of the test.

Start with a narrow question. When planners revise quantities, is there
a common scale factor we could apply to the latest file? Fit a regression
through the origin. This keeps zeros at zero. It also means the model
cannot anticipate a new requirement on a previously empty date.

.. code-block:: python

   from tutorial.renault_forecast import fit, simulate

   fitted = fit()
   print(fitted.coef_[0])  # 0.988416988...
   results = simulate(fitted, record=True)

The fit minimizes squared errors between the July 13 quantities and the
scaled July 12 quantities. To predict the next revision, multiply the
**July 13** quantities by 0.9884 and round to whole containers.

Audit the forecast inside PyCimba
---------------------------------

Keep the three-day loading rule and zero reserve fixed. Vary only the
requirements it sees. The first run uses July 12, the second uses July 13
and the third uses the fitted correction. In every run the simulator reveals
the July 14 releases and requirements one morning at a time.

:download:`renault_forecast.py <../../../tutorial/renault_forecast.py>`
extends ``Packaging``. The host binds the fitted regression with
``cb.inputs.sklearn``, which exports the predictor to ONNX. The simulation
worker calls ``self.revision.predict`` once per supplier and date at
``@cb.on_start``. The forecasts remain fixed, while each day's dispatch
responds to current inventory. At ``@cb.on_end`` the model scores the
forecasts against the withheld plan.

Sweep index 2 is the regression and replication 0 is the single replay.
The worker processes all 18 dates for each supplier in turn. Use that
order to retrieve the request for July 22.

.. code-block:: python

   from tutorial.renault import DATA, DATES, DAYS

   calls = results.revision.requests(2, 0)
   assert len(calls) == 630
   supplier = DATA["suppliers"].index("5594513")
   day = DATES.index("22/07/2021")
   call = calls[supplier * (DAYS - 1) + day - 1]
   print(call.time, call.features, round(call.values[0]))
   # 0.0 (10,) 10

For this supplier the model predicts 9.884 containers, which rounds to ten.
The largest July 13 quantity anywhere in the network is 18. Even there the
adjustment is only 0.21 containers. **All 630 forecasts round back to the
July 13 quantities.** We can check that the resulting shipments match, too.

.. code-block:: python

   import numpy as np

   latest = results.deliveries.trial(1, 0)[1]
   adjusted = results.deliveries.trial(2, 0)[1]
   np.testing.assert_array_equal(latest, adjusted)

The July 14 plan adds 22 containers across 14 previously empty supplier
dates. No multiplier could have identified those additions. A useful
follow-up would collect earlier revisions and test how often a requirement
moves to a neighboring date.

Price the forecast errors
-------------------------

.. code-block:: bash

   uv run --extra sklearn python -m tutorial.renault_forecast

Mean absolute error (MAE) counts containers per supplier and date.
Total cost adds freight, 201 per substitute and 2,170 per container above
the overnight limit each night.

.. csv-table::
   :header: "Forecast", "MAE", "Trips", "Substitutes", "Freight", "Excess cost", "Total"

   July 12, 0.167, 50, 144, 22262, 23870, 75076
   July 13, 0.148, 52, 138, 23862, 0, 51600
   Regression, 0.148, 52, 138, 23862, 0, 51600

Updating the plan adds 1,600 in freight and saves 1,206 in substitutes.
The decisive change is at just two suppliers. The update removes seven
container-nights above the limit at 7908422 and four at 23989200. Together
these account for 23,870 in avoided charges. The net saving in this replay
is **23,476**.

To trace the first seven nights, inspect the July 25 delivery to 7908422.
The older plan sends three containers and the update sends two. The supplier
uses two the next morning. Its allowance drops to zero on July 27 and
stays there through August 2. That one extra container would occupy space
for seven nights above the limit.

.. code-block:: python

   from tutorial.renault import LIMIT, N

   closing = results.closing.trial(0, 0)[1].reshape(DAYS, N - 1)
   excess = np.maximum(0, closing - LIMIT[1:].T).sum(axis=0)
   print([(code, int(n)) for code, n in zip(DATA["suppliers"], excess) if n])
   # [('7908422', 7), ('23989200', 4)]

For this loading rule the value comes from receiving the newer plan.
The regression adds no further value. In :doc:`lookahead`, we pass the
same three forecasts to a dispatcher that compares alternative shipments
before committing. Check whether the ranking of the two dispatch rules
depends on which file the dispatcher receives.
