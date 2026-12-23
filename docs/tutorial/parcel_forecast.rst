.. _tut_13:

9. Add forecast errors to a prediction
======================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** Should we book an extra sorter today?

   **You will learn to**

   * ask a fitted model for a prediction at noon
   * draw a possible afternoon from the errors the model made on other days
   * compare two staffing rules over a working week

   **Builds on** :doc:`forecasting`, for the difference between a forecast and what happens.

   **Try it.** :download:`live_forecasts.ipynb <../../tutorial/live_forecasts.ipynb>` · :doc:`Setup <notebooks>`

It's Friday at noon. The forecast says 149 parcels this afternoon. We usually book an
extra sorter above 150, so we could save the €36. But five parcels are still waiting
from Thursday. Do we count them?

A depot can sort 140 parcels each afternoon, or 180 with the extra sorter. From Monday
to Thursday each parcel left at closing costs €2 for the night and joins tomorrow's
work. On Friday a contractor takes everything left for €4 a parcel. Every Monday
we start with an empty depot.

We'll try two rules. One looks at the forecast for new parcels. The other adds
the **backlog**, the parcels already waiting. Both have to sort everything.
The difference is what the supervisor looks at before booking.

The script is :download:`tutorial/parcel_forecast.py <../../tutorial/parcel_forecast.py>`.
Run it from the repository root with

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.parcel_forecast

Step 1. Predict the afternoon
-----------------------------

We count the parcels that came in the morning. The morning crew has already
sorted them, but the count tells us something about the afternoon. Each row
of these example data gives one day's morning and afternoon counts.

.. literalinclude:: ../../tutorial/parcel_forecast.py
   :start-at: import numpy
   :end-before: DAYS =

We fit a linear regression on the first 12 days. For each of the next 12 days
we subtract the prediction from the actual afternoon count. An error of +8 means
eight more parcels came than we expected. By keeping these days out of training,
we see how the model does on days it hasn't seen.

In :doc:`forecasting` we drew a whole month before the run. Here we'll call
the fitted model inside a process. That lets us make the decision at noon and
see the effect of the error at closing.

Step 2. Live through a week
---------------------------

Read one trip round the loop as one working day.

1. At noon, count the morning parcels and predict the afternoon volume.
2. Decide whether to book the sorter. We know the backlog and the forecast.
3. At 16:00, add a sampled error to the forecast to get the actual arrivals.
4. Sort what we can. Pay for the night, or send the rest to the contractor on Friday.

.. literalinclude:: ../../tutorial/parcel_forecast.py
   :start-at: DAYS =
   :end-before: THRESHOLDS =

The clock starts at 08:00 on Monday. We draw each morning count independently,
with all counts from 80 to 135 equally likely. The call
``self.forecast.predict(self.morning.next())`` gives the model one number and
gets one number back, just like ``model.predict([[count]])[0]`` in Python.

Look at ``workload`` and ``actual``. We may add the backlog when deciding to
book. We always add it when counting the work to do, exactly once. And the
supervisor has already booked or passed when ``self.error.next()`` reveals the
afternoon's surprise.

A parcel left for two nights costs €4. We can count those **parcel nights**
with one number because every parcel costs the same to keep.

Step 3. Give both rules the same parcels
----------------------------------------

.. literalinclude:: ../../tutorial/parcel_forecast.py
   :start-at: THRESHOLDS =
   :end-before: if __name__

``cb.inputs.sklearn`` takes the fitted regression once. Each worker uses it
five times per week. The second input draws five errors with replacement.
We assume errors on busy and quiet days look much alike, and that one day's
error tells us nothing about the next. With more data we could check both.

The two sweeps give eight combinations. At each threshold the first row
ignores the backlog and the second counts it. The tags give all eight rows the
same morning counts and errors in each replication.

One Friday
-----------

The Friday at the start comes from replication 2. On Thursday both rules
had 145 parcels to sort, leaving five. On Friday morning 125 parcels came in.
The regression predicts 148.6 new parcels for the afternoon.

* **Forecast only.** 148.6 is below 150. We skip the booking.
* **With backlog.** 148.6 plus five makes 153.6. We book.

Friday brings 156 new parcels. With the five waiting, we have 161. The first
rule sends 21 to the contractor for €84. The second pays €36 and clears the
depot. Counting the backlog saves €48 this week.

.. code-block:: pycon

   >>> from tutorial.parcel_forecast import HISTORY, fit, simulate
   >>> weeks = simulate(*fit(HISTORY), replications=3)
   >>> print(weeks.cost[4:6, 2])
   [130.  82.]

Step 4. Compare 10,000 weeks
------------------------------

The first two columns of costs are euros per week. The saving is the difference
within each week, positive when counting the backlog helps.

.. code-block:: text

   Threshold   Forecast only   With backlog   Saving/week        95% CI
         130           94.45          94.66         -0.20    [-0.26, -0.15]
         140           69.85          70.49         -0.65    [-0.78, -0.51]
         150           65.49          59.79          5.70    [5.15, 6.26]
         160          104.61          70.61         34.00    [32.49, 35.52]

**At 150, counting the backlog saves €5.70 a week.** At 140 it costs a little
extra. Why? A few parcels may fit into tomorrow's spare capacity. Counting them
can push us over a low threshold and buy a €36 shift to save a few euros.

Why do we need a whole week?
----------------------------

On Friday alone, with an empty depot, we could work out the answer by hand.
Try all 12 errors and average the contractor's bill. At a forecast of 145
it comes to about €31. At 147 it passes the €36 for a sorter.

.. figure:: ../static/parcel_decision.svg
   :alt: With no backlog on Friday, the expected contractor bill passes €36
         at a forecast of about 147 parcels.
   :width: 100%
   :figclass: forecast-plot

   Friday with an empty depot. The orange line averages the bill over the
   forecast errors. The grey line assumes the forecast is exact.

On Thursday we would also need to know what those five parcels will cost us
on Friday. They might even change Friday's booking. That's why we tried the
rules over whole weeks. The confidence intervals describe the precision of
this comparison for the fitted model. We still have only 24 days of data.

.. admonition:: The idea to keep
   :class: idea-to-keep

   An error in today's forecast can change tomorrow's decision.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Regression
     - A model that predicts a number, here the afternoon count.
   * - Forecast error
     - What arrived minus what we predicted.
   * - Backlog
     - Work left over from earlier days.

What you learned
----------------

* Bind a fitted model with ``cb.inputs.sklearn`` and call ``predict`` when
  the information is there.
* Sample errors from days kept out of training. Keep them hidden until after the decision.
* Compare rules over the time their decisions have consequences.

Where next
----------

We could have drawn all five morning counts in advance. In :doc:`dispatch_forecast`
the model needs a departure time that we only learn when a van comes back.

* :doc:`../concepts/predictions` explains how predictions during a trial work.
* The :ref:`comparison with SimPy <sklearn-simpy-benchmark>` times a single day.
