.. _tut_10:

10. Predict from the simulation state
=====================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** Which van should take the longer trip?

   **You will learn to**

   * predict from a departure time that only the simulation knows
   * give each trip its own luck, whichever van takes it
   * compare a fixed assignment with two rules that wait for the first van back

   **Builds on** :doc:`parcel_forecast`, for regression and forecast errors.

   **Try it.** :download:`live_forecasts.ipynb <../../tutorial/live_forecasts.ipynb>` · :doc:`Setup <notebooks>`

Two vans leave at 07:00. When they come back there are two more trips waiting.
South is due first. North is more than twice as far. Which one would you give
to the first van back?

The dispatcher expects van A back at 07:36 and van B at 07:39. She puts the
North paperwork in van A's tray. At 07:34 van B pulls in. Should she swap the
paperwork?

.. figure:: ../static/tut_10_dispatch.svg
   :alt: B returns at 07:34 and A at 07:41. Giving North to B brings it back
         at 08:33 instead of 08:42. Both vans now meet their deadlines.
   :width: 100%
   :figclass: forecast-plot

   The same morning twice. Swapping the paperwork saves a €40 late charge.

In :doc:`parcel_forecast` the morning count was independent of our decisions.
Here the duration of a trip depends on when it starts. To learn when North
starts, we have to let both vans drive and see which one gets the job.

The script is :download:`tutorial/dispatch_forecast.py <../../tutorial/dispatch_forecast.py>`.

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.dispatch_forecast

The four trips
--------------

We measure time in minutes from 07:00. The number of stops on each trip is
drawn uniformly from its range. Each van leaves again as soon as it returns.

.. list-table::
   :header-rows: 1

   * - Trip
     - Round trip
     - Stops
     - Return by
   * - Van A's first trip
     - 8 km
     - 8 to 12
     - No deadline
   * - Van B's first trip
     - 10 km
     - 7 to 11
     - No deadline
   * - North
     - 18 km
     - 8 to 16
     - 08:40 (100 minutes)
   * - South
     - 8 km
     - 6 to 12
     - 08:25 (85 minutes)

Each van costs €0.50 per minute until it finishes. Each late return costs
another €40. We try three rules.

* **Fixed.** At 07:00 give North to the van that we expect back first.
  If the predictions are equal, give it to A.
* **Earliest deadline.** Give South to the first van back.
* **Longest trip.** Give North to the first van back.

Step 1. Estimate the duration of a trip
---------------------------------------

Each row describes a completed trip. The first three columns give distance,
number of stops and departure time. The last column gives the minutes it took.

.. literalinclude:: ../../tutorial/dispatch_forecast.py
   :start-at: from enum
   :end-before: class Rule

With these data, leaving ten minutes later adds about three minutes to the
predicted duration, holding distance and stops fixed. So seven minutes spent
waiting for van A can cost North more than seven minutes.

We add a sampled **residual** to each prediction. To keep the example small
we use the errors on these 20 trips. For a study, set aside trips to measure
the errors as in :doc:`parcel_forecast`. We assume a slow trip doesn't make
another slow. If both vans meet the same traffic jam, that assumption needs
checking.

Step 2. Let the vans come back
------------------------------

The two processes share one flag, ``returned``. The first one back finds it
false and sets it to true before leaving again. The other van takes the
remaining trip. If they return together, both trips leave at the same time
and it doesn't matter which van takes which.

.. literalinclude:: ../../tutorial/dispatch_forecast.py
   :start-at: class Rule
   :end-before: def simulate

``plan`` makes the two predictions at 07:00. Only these estimates go into
the fixed assignment. The processes add the errors when they drive.

Look at the call for North. ``predict(18, self.north.next(), cb.now())``
passes the three **features** in training order. The clock gives the third
one. The prediction itself takes no simulation time. The call to ``cb.hold``
advances the van by the predicted minutes plus its error, rounded to the
nearest minute.

Step 3. Give each trip its own error
-------------------------------------

.. literalinclude:: ../../tutorial/dispatch_forecast.py
   :pyobject: simulate

If North has a difficult morning, it should have a difficult morning under
all three rules. That's what ``IndexedInput`` buys us. North gets
``self.error[2]`` even if it leaves last. A call to ``next()`` would give
the third error to whichever trip leaves third.

.. admonition:: Under the hood
   :class: under-the-hood

   PyCimba checks the number of features in each request. Keeping their names
   in ``metadata`` helps us check the order. The worker uses float32 numbers,
   so a prediction can differ slightly from the fitted model's. See
   :ref:`the conversion check <input-prediction-check>`.

Here's the morning in the picture. Turn on recording and read the last
two requests of replication 7.

.. code-block:: pycon

   >>> from tutorial.dispatch_forecast import Rule, TRIPS, fit, simulate
   >>> days = simulate(fit(TRIPS), TRIPS, record=True, replications=8)
   >>> for rule in (Rule.FIXED, Rule.LONGEST_TRIP):
   ...     calls = days.duration.requests(rule, 7)
   ...     print([call.features for call in calls[2:]], days.cost[rule, 7])
   [(8, 6, 34.0), (18, 10, 41.0)] 129.0
   [(18, 10, 34.0), (8, 6, 41.0)] 89.0

The ten stops at North stay the same. Leaving at 07:34 instead of 07:41
brings North back at 08:33 instead of 08:42. South still makes it by 08:25.

Step 4. Run 10,000 mornings
---------------------------

.. literalinclude:: ../../tutorial/dispatch_forecast.py
   :pyobject: main

.. code-block:: text

   Rule                North late   South late   Cost/day
   Fixed                    31.2%        23.7%     111.05
   Earliest deadline        58.2%         5.8%     114.68
   Longest trip             26.2%        27.1%     110.38
   Saving over fixed  0.67 euros (95% CI [0.48, 0.87])

**Giving North the first van back costs least on average.** The saving over
the fixed plan is only €0.67 a morning. On many mornings the expected van
comes back first anyway.

Look at South before recommending the change. The earliest deadline rule
cuts South's late returns to 5.8%, but leaves North late more than half
the time. If the two customers pay different penalties, try those prices
before you choose.

.. admonition:: The idea to keep
   :class: idea-to-keep

   The time a van comes back becomes an input to its next prediction.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Feature
     - A number the model uses to predict, such as a departure time.
   * - Residual
     - The duration we observed minus the duration the model predicted.
   * - Indexed input
     - A draw that belongs to a particular thing, here a trip, whichever
       order we ask for it in.

What you learned
----------------

* Use ``cb.now()`` when the time of an event is one of the model's features.
* Use an indexed input to compare different assignments on the same trips.
* Check which customer bears the cost of a saving.

Where next
----------

The vans looked at the clock. In :doc:`rolling_forecast` we look back at the
latest orders in the warehouse and use them to predict tomorrow's demand.
