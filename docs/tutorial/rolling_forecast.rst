.. _tut_11:

11. Update a forecast as new data arrive
========================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** Is it worth looking at the newest orders before we pay?

   **You will learn to**

   * update a forecast every simulated day
   * keep a policy from seeing the future
   * measure what perfect knowledge would be worth

   **Builds on** :doc:`forecasting`, for the warehouse, and :doc:`parcel_forecast`.

   **Try it.** :download:`live_forecasts.ipynb <../../tutorial/live_forecasts.ipynb>` · :doc:`Setup <notebooks>`

In :doc:`forecasting` the warehouse made its forecast once, for the whole month. It then brought
a pallet forward whenever stock fell below 40 cases on Monday or Tuesday. But each evening it
learns something new: how many cases were ordered today.

On Tuesday evening there's only one more day of orders to fill
before Thursday's truck arrives. Could we save some of the €60
freight charge by checking the forecast for Wednesday?

We'll compare two policies on the same four-week demand paths.
Both use the 40-case threshold. On Tuesday the second policy also
requires the forecast for Wednesday to exceed the remaining stock.

We train a random forest with **skforecast** and give the fitted
estimator to ``cb.inputs.sklearn``. At each daily cut-off, a simulation worker
uses the last two observations in its trial to forecast tomorrow's orders.

The script is :download:`tutorial/rolling_forecast.py <../../tutorial/rolling_forecast.py>`.
It reuses the inventory model and the demand generator from
:download:`tutorial/forecasting.py <../../tutorial/forecasting.py>`.
The ``sklearn`` extra supplies the training and prediction tools.
If you downloaded the scripts separately, install ``pycimba[sklearn]``
and ``statsmodels`` for the demand generator. The checkout already
includes statsmodels in the development environment.

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.rolling_forecast

Orders and forecasts
--------------------

The simulation needs two inputs with different roles.

* ``demand`` gives the orders customers place each day. We use
  the statsmodels generator from :doc:`forecasting` to draw one month of
  orders per replication. Expediting a pallet has no effect on
  incoming orders, so we can reuse the same paths for every policy.
* ``forecast`` gives the warehouse's estimate of tomorrow's orders.
  At each cut-off the warehouse has seen today's orders, including
  any it couldn't fill. It can use those observations in a forecast.

.. figure:: ../static/tut_11_rolling.svg
   :alt: Actual daily orders on path 0 and the forecast made one day
         earlier. Tuesday's update predicts 28.5 cases for Wednesday.
         The warehouse has 38 cases left and Wednesday's orders are 18.
   :width: 100%
   :figclass: forecast-plot

   The blue line starts on Tuesday with the forecast made on Monday.
   Wednesday's orders first affect the forecast for Thursday.

On path 0 the warehouse starts with 100 cases. Customers order 32
on Monday and 30 on Tuesday, leaving 38. The original rule expedites
a pallet. The new rule waits because the forecast is only 28.5 cases.
On this path 18 orders arrive on Wednesday. Waiting saves €60 in
freight and €3 in overnight storage.

Step 1. Fit a one-day forecast with skforecast
-----------------------------------------------

The first three daily counts in ``HISTORY`` are 14, 23 and 18.
To predict the third day, we could have used the previous day's 23
orders and the 14 orders from two days earlier. These are **lag 1**
and **lag 2**. The first training row is therefore ``[23, 14]``
and its target is 18.

.. literalinclude:: ../../tutorial/rolling_forecast.py
   :start-at: LAGS = 2
   :end-before: def forecast_input

`ForecasterRecursive <https://skforecast.org/latest/api/ForecasterRecursive.html>`_
builds the 40 training rows from the six weeks of orders and fits
the forest. We call ``fit`` once, before running any replications.

Step 2. Bind the fitted estimator
-----------------------------------

The fitted forest is available as ``forecaster.estimator``. It expects
two numbers, ``lag_1`` and ``lag_2``, and returns tomorrow's expected
orders. We bind it to a warehouse just as we bound the trip duration
in :doc:`dispatch_forecast`.

.. code-block:: python

   forecaster = fit(HISTORY)
   warehouse = RollingWarehouse()
   warehouse.forecast = cb.inputs.sklearn(forecaster.estimator)

skforecast builds the lag columns during training. During the simulation
each warehouse has its own order history and must supply those columns
in the same order. ``forecaster.create_predict_X(steps=1)`` shows the
first row. The last two historical counts are 37 and 29, so the row is
``[29, 37]``, most recent first.

.. admonition:: Under the hood
   :class: under-the-hood

   The script checks this order and records it in the source's metadata. It also checks for
   transformations that skforecast performs outside the estimator. For example, if the forest
   learned differences between successive counts, passing the counts directly would give the
   wrong forecast. See :doc:`../guides/custom_sources` for how to check a model.

   .. literalinclude:: ../../tutorial/rolling_forecast.py
      :pyobject: forecast_input

Step 3. Use the forecast in the replenishment rule
--------------------------------------------------

The ``Warehouse`` process calls ``reorder_point(day, orders)`` after
filling each day's orders. All the delivery events, stock accounting
and costs stay as they were. We override just this
method, and it does three things:

1. Write down today's orders and move yesterday's one place back.
2. Ask the forest for tomorrow's orders.
3. On Tuesday, bring the pallet forward only if the stock is below the forecast as well.

.. literalinclude:: ../../tutorial/rolling_forecast.py
   :pyobject: RollingWarehouse

``lags`` holds the most recent orders, newest first. Every replication
starts with Sunday's 29 and Saturday's 37 orders. Each day shifts the
array by one and stores the new count as lag 1. Passing the array to
``predict`` sends its elements in order, so ``predict(self.lags)`` is the
same request as ``predict(self.lags[0], self.lags[1])``. A forecaster
with 28 lags needs only a longer array. On path 0 the first three
calls are

.. list-table::
   :header-rows: 1

   * - Cut-off
     - ``predict(lag_1, lag_2)``
     - Forecast
   * - Monday
     - ``predict(32, 29)``
     - 28.47 cases for Tuesday
   * - Tuesday
     - ``predict(30, 32)``
     - 28.50 cases for Wednesday
   * - Wednesday
     - ``predict(18, 30)``
     - 27.06 cases for Thursday

Today's count becomes lag 1 as soon as it is observed. Tomorrow
we'll shift it to lag 2. This gives us a **rolling forecast**: a new
one-day forecast every day. Asking skforecast for 28 steps
at the start would feed its own predictions back as future lags.

On Tuesday, ``stock < min(40, tomorrow)`` tests both conditions at
once. With 38 cases left, the old rule expedites because 38 is below 40. The new rule
also asks whether 38 is below the forecast of 28.5. It isn't, so the stock should
last and the warehouse waits. We make a forecast every day to plot the series above. If you
only need the Tuesday decision, call ``predict`` on Tuesdays and keep
shifting ``lags`` every day. That reduces the number of predictions
from 28 to four per month.

When the observed demand is stored in advance, it's easy to read a
value by mistake before it would be known. The warehouse declares

.. literalinclude:: ../../tutorial/forecasting.py
   :start-at: demand: cb.Series
   :end-before: threshold: cb.Param
   :dedent: 4

Each day starts at an integer time and the cut-off is half a day
later. Tuesday's orders are available at time 1.5. Reading Wednesday's
orders then would fail the trial. A forecast for Wednesday is
available because it uses only the orders through Tuesday.

Step 4. Measure the effect of knowing Wednesday's orders
--------------------------------------------------------

A forecast that is always right is called **perfect information**. Nobody has it, but in a
simulation we can pretend. It shows the most that a better forecast could gain.

Suppose we knew exactly how many cases customers
would order tomorrow. We can run this experiment by removing the
availability restriction on a separate model.

.. literalinclude:: ../../tutorial/rolling_forecast.py
   :pyobject: PerfectInformation

This policy still uses the 40-case threshold. It skips a Tuesday
expedite if the stock on hand will cover all of Wednesday's orders.
It's a benchmark for this particular rule. It doesn't optimize the
schedule or account for the cost of obtaining better information.

Step 5. Compare costs and stockouts
-----------------------------------

.. literalinclude:: ../../tutorial/rolling_forecast.py
   :pyobject: simulate

.. literalinclude:: ../../tutorial/rolling_forecast.py
   :pyobject: compare

.. admonition:: Under the hood
   :class: under-the-hood

   ``forecast_input`` converts the forest once, before the experiment. Over 10,000 months the
   workers make 280,000 predictions without calling Python for any of them.

   The three model classes have different names. The explicit tag ``"warehouse.demand"`` gives
   the demand input the same random stream as in :doc:`forecasting`, so row 0 of each result
   refers to the same months.

.. literalinclude:: ../../tutorial/rolling_forecast.py
   :pyobject: main

We stack the three cost rows to compare the policies month by
month. ``Expedited`` is the mean number of pallets brought forward.
``Stockout`` is the proportion of months with at least one unfilled
order. Costs are in euros per four weeks.

.. code-block:: text

   Tuesday rule     Expedited   Stockout     Mean            95% CI
   Below 40              1.61      27.1%   852.58  [836.28, 868.88]
   Forecast              1.07      38.2%   836.84  [820.58, 853.11]
   Known orders          1.25      27.1%   829.81  [813.40, 846.22]
   Forecast minus below 40  -15.74 euros (95% CI [-16.79, -14.69])

Over 10,000 simulated months, the updated forecast saves an estimated
**€15.74 per month**. Stockouts rise by **11.1 percentage points**.
If the warehouse must fill every order in at least 70% of months,
the original rule meets that target in this experiment and the
forecast rule falls short.

The forecast rule waits more often, which saves freight. Sometimes the forecast is
too low, and then the warehouse runs out. That is why the cost falls while the
stockouts rise.

The known-orders rule brings forward more pallets than the forecast
rule. It still costs less because it avoids lost sales. These
estimates apply to the sampled demand model. To assess the forest's
forecast accuracy, check it on later orders held out of training.

.. admonition:: The idea to keep
   :class: idea-to-keep

   New information is only worth something if it changes what you do.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Lag
     - An earlier value of the same series. Lag 1 is today when you predict
       tomorrow.
   * - Rolling forecast
     - A forecast that is made again every day with the newest orders.
   * - Information available
     - What the warehouse can really know at that moment. A policy that uses
       more than this looks better than it can ever be.
   * - Perfect information
     - A test with a forecast that is always right. It shows the most that a
       better forecast could gain.

What you learned
----------------

* skforecast builds the lagged training data. Pass its fitted estimator
  to ``cb.inputs.sklearn``.
* Each trial keeps its own history and passes the observations to
  ``forecast.predict`` in training order.
* ``available_after`` enforces the observation time of each bucket.
  Relax it explicitly when measuring a perfect-information benchmark.

Where next
----------

So far every model predicted a *number*: orders, parcels, minutes. Some questions have
another kind of answer. Is the customer home? Will the job be late? In
:doc:`delivery_classifier` the model predicts how *likely* something is.

* :doc:`../guides/custom_sources` shows how to request a whole forecast
  in one call, record the inputs and replay a decision.
* :doc:`../guides/comparing` covers paired comparisons and uncertainty.
