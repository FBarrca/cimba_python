.. _tut_8:

7. Simulate with a demand forecast
==================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** Is it worth paying to bring a delivery forward?

   **You will learn to**

   * turn a forecast into many possible months
   * compare rules on the same months
   * tell the uncertainty of demand from the uncertainty of your estimate

   **Builds on** :doc:`inventory`, for daily ``Series`` inputs.

   **Try it.** :download:`forecasts.ipynb <../../tutorial/forecasts.ipynb>` · :doc:`Setup <notebooks>`

In :doc:`inventory` we replayed and resampled the past. That works if next month looks like
the months you recorded. Often it doesn't. Sales grow, and the decision you have to make is
about the weeks ahead. Then you need a **forecast**.

Here is such a decision. A warehouse has 100 cases in stock on Monday morning, and its next
delivery is due on Thursday. The forecast says 32 cases a day, so four cases should be left
on Wednesday evening. For €60 we can bring one pallet forward. Should we?

With one number per day, a **point forecast**, you would say no: the stock just lasts. But
some days bring 40 orders. What matters is how *often* orders exceed those 100 cases, and by
how much. One number can't tell you that.

So we don't use one forecast of the month, but many. We fit a forecast with **statsmodels**
and draw **sample paths** from it. Each path is one possible sequence of daily orders over
the next four weeks.

.. figure:: ../static/tut_8_forecast.svg
   :alt: Observed demand up to day zero, followed by six 28-day paths.
         The point forecast stays at 32 cases per day. The 90% prediction
         interval widens from 21–43 cases to 15–48.
   :width: 100%
   :figclass: forecast-plot

   The forecast starts after day zero. The dashed line gives the
   point forecast. The band spans the 5th to 95th percentiles for
   each day. Paths 0 and 3 are highlighted. The grey lines show
   four more draws from the same forecast.

We'll run three replenishment policies on each path and average the
costs across paths. This **Monte Carlo simulation** gives an estimate
of the monthly cost and stockout probability for each policy.

The script is :download:`tutorial/forecasting.py <../../tutorial/forecasting.py>`.
The development environment includes statsmodels and SciPy.

.. code-block:: console

   $ uv run python -m tutorial.forecasting

The inventory model
-------------------

We use a four-week planning month. Each Thursday morning the warehouse
receives eight pallets of 30 cases each. Stock carries over from one
week to the next.

After filling orders on Monday or Tuesday, the warehouse can **expedite**
one of that week's pallets for €60. It then arrives the next morning.
The other seven pallets still arrive on Thursday.

The policy has one parameter, ``threshold``. We expedite if the stock
remaining after shipments falls below this value. We'll try thresholds
of 0, 40 and 60 cases. Stock can't go negative, so a threshold of 0
keeps every delivery on its original schedule.

In words, one day in the simulation goes like this:

1. **Midday.** The day's orders are in. Ship what we can. What we can't ship is lost.
2. **Is it Monday or Tuesday, and is the stock below the threshold?** Then pay €60, and
   one pallet comes tomorrow morning instead of on Thursday.
3. **Evening.** Pay for storing what is left.

Read the code with these three steps in mind. ``ship_orders`` is the part that matters.

.. literalinclude:: ../../tutorial/forecasting.py
   :start-at: import numpy
   :end-before: # Six weeks

.. literalinclude:: ../../tutorial/forecasting.py
   :pyobject: Warehouse

* **Demand** is a ``Series`` with one value per day. Time 0 is Monday
  morning and 0.5 is Monday's order cut-off. The process reads
  ``self.demand.now()`` at each cut-off. ``available_after=0.5``
  keeps the day's orders unavailable until then.
* **Replenishment** uses the same fixed threshold every day. In
  :doc:`rolling_forecast` we'll change ``reorder_point``
  to use an updated estimate of tomorrow's orders.
* **Deliveries** are scheduled events. Expediting cancels the event
  for one pallet and reschedules it half a day after the cut-off.
  Every policy receives the same 240 cases a week.
* **Cost** includes freight, €0.10 per case held overnight and €20
  in lost profit per case the warehouse can't ship. Unfilled orders
  are lost.

Step 1. Fit the demand forecast
-------------------------------

The example data cover six weeks of daily orders, oldest first. Each
observation includes all the cases customers ordered. Using shipments
would understate demand on days when the warehouse ran out.

.. literalinclude:: ../../tutorial/forecasting.py
   :start-at: HISTORY =
   :end-before: class DemandForecast

Demand averaged 21.6 cases a day in the first two weeks and 32.4 in
the last two. Sampling days uniformly from all six weeks would give
the earlier, quieter weeks just as much weight as the recent ones.

`Simple exponential smoothing`_ gives more weight to recent observations.
It adjusts the estimated level of demand by a fraction of each day's
forecast error. The initial level is 14 cases, the first observation.
Statsmodels estimates the fraction at about 0.20. If demand exceeds
the forecast by ten cases, the next forecast rises by about two.

.. literalinclude:: ../../tutorial/forecasting.py
   :pyobject: DemandForecast

``__init__`` fits the model once and saves the forecast errors, or
*residuals*, centred on zero. To draw a path, we sample one error per
day with replacement. Statsmodels then `simulates the path`_, updating
the demand estimate after each simulated day. The result is rounded
to whole cases and clipped at zero.

Step 2. Bind the forecast to a Series
-------------------------------------

``Warehouse`` already declares ``demand`` as a daily ``Series``.
Pass the fitted Python object to ``cb.inputs.generated`` and assign
the resulting input source to that field.

.. code-block:: python

   forecast = DemandForecast(HISTORY)
   warehouse = Warehouse()
   warehouse.demand = cb.inputs.generated(forecast)

The first line fits the forecast. The last line tells PyCimba where to
get the orders when the experiment runs. The forecast is an ordinary
Python object. To supply one path at a time, all it needs is a
``generate(rng, length)`` method.

* ``rng`` is the NumPy random generator PyCimba supplies for this
  replication. Use it for all random draws so the experiment seed
  also controls the forecast.
* ``length`` is the number of values the series needs. A 28-day
  window and ``step=1`` give ``length=28``.

Return a one-dimensional array of shape ``(28,)`` in time order.
For example, path 3 starts with ``[32, 41, 34, 24]``. The call to
``self.demand.now()`` returns 32 on Monday, 41 on Tuesday, 34 on
Wednesday and 24 on Thursday. If your forecasting library already
samples complete paths, ``generate`` can return one directly.

You can also pass a plain function with the same arguments. For example,
``cb.inputs.generated(forecast.generate)`` draws one path at a time.
The example passes the fitted object so it can prepare several paths
together. See :doc:`../guides/custom_sources` for the batch protocol.

Running a fixed forecast
~~~~~~~~~~~~~~~~~~~~~~~~

The script puts the setup in ``simulate``. Its ``demand`` argument
accepts any source suitable for this series. First we'll pass a fixed
trace to calculate the cost at the point forecast.

.. literalinclude:: ../../tutorial/forecasting.py
   :pyobject: simulate
   :emphasize-lines: 3

.. literalinclude:: ../../tutorial/forecasting.py
   :start-at: point = np.rint
   :end-before: months = simulate
   :dedent: 4

The fitted level is 31.7 cases a day, rounded to 32. ``cb.inputs.trace``
replays those 28 values. Demand is the only random input, so one
replication per policy is sufficient here.

Without expediting, closing stock is 68, 36 and 4 cases on the first
three days. Each week the warehouse receives 240 cases and ships 224.
The 40-case rule brings a pallet forward in week 1 and the 60-case
rule does so in weeks 1 and 2. Each trip adds €60 in freight and €3
for storing 30 cases for one extra night. **Keeping the original
schedule costs least** at the point forecast.

Step 3. Sample a path per replication
-------------------------------------

Pass the forecast object to ``cb.inputs.generated``. Calling
``generate`` yourself and passing its result to ``cb.inputs.trace``
would repeat a single sampled month in every replication.

.. literalinclude:: ../../tutorial/forecasting.py
   :start-at: months = simulate
   :end-before: cost = months.cost.summary()
   :dedent: 4

We assume that expediting a pallet has no effect on incoming orders.
This lets us try all three thresholds on the **same path** in each
replication, using common random numbers as in :doc:`harbor`.
There are 100,000 independent demand paths and 300,000 trials.

Prediction intervals and sample paths
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``record=True`` keeps the generated orders for inspection. By default
PyCimba can regenerate a path from its seed. ``months.demand.prefix(0, r)``
returns the orders read by design point 0 in replication ``r``.

Stack the paths into an array with one row per replication and one
column per day. The 5th and 95th percentiles down each column give
the **90% prediction interval** in the opening figure.

.. code-block:: python

   replications = months.cost.shape[1]
   paths = np.stack([months.demand.prefix(0, r) for r in range(replications)])
   lower, upper = np.quantile(paths, [0.05, 0.95], axis=0)
   for day in (0, 27):
       print(f"Day {day + 1:2d}   {lower[day]:.0f} to {upper[day]:.0f} cases")
   inside = (lower <= paths) & (paths <= upper)
   print(inside.all(axis=1).sum())

.. code-block:: text

   Day  1   21 to 43 cases
   Day 28   15 to 48 cases
   22232

The interval applies to each day separately. In this experiment,
22,232 of the 100,000 paths stay inside the band on **all 28 days**.

One path, three policies
~~~~~~~~~~~~~~~~~~~~~~~~

Read across a row to see the sequence the warehouse received. Here
are the first seven days, the month's total demand and the three
monthly costs for the two highlighted paths.

.. code-block:: python

   for r in (0, 3):
       orders = paths[r].astype(int)
       print(r, orders[:7], orders.sum(), months.cost[:, r])

.. code-block:: text

   0 [32 30 18 19 27 22 26] 718 [613.6 676.6 676.6]
   3 [32 41 34 24 37 42 30] 1034 [1274.3  837.8  899.4]

On path 0 the warehouse can fill every order without expediting.
On path 3 the first two days leave 27 cases in stock. Wednesday's
orders total 34 cases.

.. figure:: ../static/tut_8_binding.svg
   :alt: Path 3 leaves 68 cases on Monday and 27 on Tuesday. The 40-case
         rule brings in 30 cases on Wednesday, leaving 23 after shipments.
         Without the pallet seven cases go unfilled.
   :width: 100%
   :figclass: forecast-plot

   Daily orders appear below each day. Both the 40-case and the
   60-case rules expedite on Tuesday. The upward step marks the
   pallet's arrival on Wednesday morning.

The 40-case rule costs €63 more than waiting on path 0 and €436.50
less on path 3. To decide which rule to use, we need to average the
costs over all the sampled months.

Step 4. Estimate cost and stockout risk
---------------------------------------

The **Monte Carlo estimate** of expected monthly cost is the mean
of the costs computed separately for each path. The order of these
operations matters. A shortage of seven cases costs €140. A surplus
of seven on another path doesn't recover those sales.

``summary()`` computes statistics across replications for each policy.
``confidence_interval(0.95)`` returns lower and upper limits for each
mean using Student's t distribution. This calculation uses the optional
SciPy dependency. For the probability of a stockout we average
``months.lost > 0``, which contributes one for each month with lost sales.

.. literalinclude:: ../../tutorial/forecasting.py
   :start-at: cost = months.cost.summary()
   :end-before: change = months.cost.compare
   :dedent: 4

.. code-block:: text

   Rule         Point    Mean            95% CI   Expedited   Stockout
   Never       372.80  983.96  [978.08,  989.84]        0.00      51.0%
   Below 40    435.80  855.66  [850.53,  860.79]        1.59      27.2%
   Below 60    498.80  903.97  [898.92,  909.01]        2.36      25.7%

Costs are in euros per month. **Below 40** has the lowest mean cost,
€855.66, and expedites 1.59 pallets per month on average. Raising the
threshold to 60 reduces stockout risk by 1.5 percentage points and
adds about €48 to the monthly cost.

Compare the first two columns. **The cost of the average month isn't the average
cost.** At the point forecast, never expediting costs €372.80 and is the best rule.
Over all the possible months it costs €983.96 and is the worst. The point forecast
has no busy weeks, so it can't show what waiting may cost. :doc:`averages` shows the
same effect in a whole plant.

How many replications?
~~~~~~~~~~~~~~~~~~~~~~

We can see how the estimate changes by taking the first 1,000 columns
of ``months.cost``, then the first 10,000, then all 100,000. Each column
is one simulated month. The following code prints the mean and the
half-width of its 95% confidence interval for the 40-case rule.

.. code-block:: python

   for n in (1_000, 10_000, 100_000):
       estimate = cb.Samples(months.cost[:, :n]).summary()
       lo, hi = estimate.confidence_interval(0.95)
       margin = (hi[1] - lo[1]) / 2
       print(f"{n:7,}  {estimate.mean[1]:.2f} ± {margin:.2f}")

.. code-block:: text

     1,000  819.04 ± 46.54
    10,000  852.58 ± 16.30
   100,000  855.66 ± 5.13

.. figure:: ../static/tut_8_paths.svg
   :alt: Running mean monthly costs from 1,000 to 100,000 replications.
         The three 95% confidence bands narrow. Final means are €983.96
         for never, €903.97 for below 60 and €855.66 for below 40.
   :width: 100%
   :figclass: forecast-plot

   Each line gives the mean cost up to that replication. The shaded
   bands give 95% confidence intervals at each sample size. The
   horizontal axis uses a logarithmic scale.

The **confidence interval** measures the precision of the estimated
mean for the fitted forecast. Its width typically decreases in
proportion to the inverse square root of the replication count.
The **prediction interval** in the opening figure describes how
much future orders can vary. Running more replications improves our
estimate of that range without making demand any more predictable.

Paired comparisons
~~~~~~~~~~~~~~~~~~

To estimate the saving, compare the two costs **within each month**.
As in :doc:`harbor`, ``compare`` subtracts point 0
from point 1 and summarises the paired differences.

.. literalinclude:: ../../tutorial/forecasting.py
   :start-at: change = months.cost.compare
   :end-before: if __name__
   :dedent: 4

.. code-block:: text

   Below 40 minus never  -128.30 euros (95% CI [-129.54, -127.06])

The 40-case rule saves an estimated **€128.30 per month**, with a
95% confidence interval of €127.06 to €129.54. Both rules tend to
be expensive in the same months. Pairing removes much of that common
variation from the estimate of the saving.

The 40-case rule expedites 1.59 pallets per month on average. Each
extra euro per trip adds about €1.59 to its mean monthly cost. The
policy depends only on stock, so changing the price leaves the
shipment dates unchanged. We can calculate the **break-even rate**
directly.

.. code-block:: python

   break_even = 60 - change.difference / expedited[1]
   print(f"€{break_even:.2f} per trip")

.. code-block:: text

   €140.49 per trip

Checking the forecast
~~~~~~~~~~~~~~~~~~~~~

To check the forecast itself, reserve some months of actual orders.
Compare how often demand before each Thursday delivery exceeds the
stock available and by how much. Check runs of high demand as well.
If large forecast errors tend to occur on successive days, drawing
the errors independently can understate the cost of waiting.

.. admonition:: The idea to keep
   :class: idea-to-keep

   The cost of the average month isn't the average cost.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Point forecast
     - One number per day: the best single guess.
   * - Sample path
     - One possible future: a whole month of daily orders, drawn from the
       forecast.
   * - Prediction interval
     - The range in which most future orders should fall. It describes the
       *demand*.
   * - Confidence interval
     - The range in which the true average cost probably lies. It describes
       *our estimate*, and gets narrower with more replications.
   * - Residual
     - A past forecast error: what really happened minus what the forecast
       said.
   * - Stockout
     - Running out of stock while customers still want to buy.

What you learned
----------------

* ``cb.inputs.trace`` replays a point forecast. ``cb.inputs.generated``
  draws a sample path for each replication from an external model.
* A prediction interval describes future orders. A confidence interval
  measures the precision of an estimated mean or paired difference.
* Run the policies on the same demand paths to estimate the savings
  from changing the replenishment rule.

Where next
----------

This warehouse had one series of demand. Many businesses have several, and they get busy on
the same days. :doc:`joint_forecasting` shows what goes wrong when you forecast them one by
one.

We tried three thresholds by hand. We'll come back to this warehouse twice: in
:doc:`rolling_forecast`, to look at the newest orders before we pay, and in
:doc:`optimization`, to find the best threshold.

.. _Simple exponential smoothing: https://www.statsmodels.org/stable/generated/statsmodels.tsa.holtwinters.SimpleExpSmoothing.html
.. _simulates the path: https://www.statsmodels.org/stable/generated/statsmodels.tsa.holtwinters.HoltWintersResults.simulate.html
