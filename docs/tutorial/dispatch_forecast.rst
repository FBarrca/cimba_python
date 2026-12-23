.. _tut_10:

10. Predict from what happens in the simulation
===============================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** Which trip should leave first?

   **You will learn to**

   * predict from something that only the simulation knows, such as a departure
     time
   * give each route its own luck, whatever the order

   **Builds on** :doc:`parcel_forecast`, for models bound with ``inputs.sklearn``.

   **Try it.** :download:`live_forecasts.ipynb <../../tutorial/live_forecasts.ipynb>` · :doc:`Setup <notebooks>`

A van makes two round trips each morning. North has more stops and
an earlier deadline. South is closer to the depot. Which trip should
leave first?

In :doc:`parcel_forecast` the model needed a count that we could have drawn beforehand. Here
it needs the time at which the van leaves, because later trips take longer.
We only know the second departure time once the van is back from its first trip, and that
depends on which trip we chose to do first. No table made in advance can tell us. The
simulation has to run to find out.

.. figure:: ../static/tut_10_dispatch.svg
   :alt: On day 3, North first finishes at 08:44, a minute before
         South's deadline. South first finishes at 08:37, two minutes
         after North's deadline.
   :width: 100%
   :figclass: forecast-plot

   The same deliveries in a different order. The shorter working day
   incurs a late return charge.

We fit a model of trip duration with scikit-learn and bind it as before. The
process asks that model for a prediction each time the van leaves the depot. The departure time for the second
trip is the return time from the first, which varies across replications.

The script is :download:`tutorial/dispatch_forecast.py <../../tutorial/dispatch_forecast.py>`.
Install ``pycimba[sklearn]`` to train and run the predictor.

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.dispatch_forecast

The two trips
-------------

The van leaves at 07:00. It starts the second trip as soon as it
returns. We measure time in minutes from 07:00.

.. list-table::
   :header-rows: 1

   * - Trip
     - Round trip
     - Stops
     - Return by
   * - North
     - 18 km
     - 8 to 16
     - 08:35 (95 minutes)
   * - South
     - 8 km
     - 6 to 12
     - 08:45 (105 minutes)

The van costs €0.50 per minute. Each late return costs a further €40.
We draw each route's number of stops uniformly from its range.

Step 1. Estimate the duration of a trip
---------------------------------------

Each row in the example data describes a completed trip. The first
three columns give distance, number of stops and departure time.
The last column gives the number of minutes the trip took.

.. literalinclude:: ../../tutorial/dispatch_forecast.py
   :start-at: import numpy
   :end-before: class Van

``LinearRegression`` estimates a mean duration, with an intercept.
With these data, leaving ten minutes later adds about three minutes to
the predicted trip time, holding distance and the number of stops fixed.

The fitted mean alone would give the same duration for every trip
with the same inputs. For North with 12 stops at 07:00, the model says 53 minutes.
Real trips differ from the model by up to five minutes either way. To sample a duration, we'll add one of the
**residuals** from the fit, drawn with replacement. This assumes the
spread of the errors is much the same across trips and that an
unusually slow trip doesn't make the next one unusually slow too.

Step 2. Pass the departure time to the model
--------------------------------------------

The van does the same thing twice, once for each trip:

1. Look at the clock. That is the departure time.
2. Ask the model how long this trip takes when it leaves now.
3. Add this morning's surprise for the route, and drive.
4. Back at the depot, pay for the time, and for being late.

The second time around, step 1 gives a different answer, because the first trip took time.

.. literalinclude:: ../../tutorial/dispatch_forecast.py
   :pyobject: Van

``duration`` is an ordinary ``cb.Input[float]``. The arguments to
``predict`` are the model's features, in the order we fitted them. For the
North trip the process passes 18, the day's number of stops at North,
and the current simulation time. Here's how we bind the fitted model to
that input.

.. code-block:: python

   fitted = fit(TRIPS)
   van = Van()
   van.duration = cb.inputs.sklearn(fitted)

.. admonition:: Under the hood
   :class: under-the-hood

   PyCimba converts the fitted model once and checks that each ``predict`` passes three
   features. It can't check their order, so the experiment below keeps their names in
   ``metadata``. The worker computes with float32 numbers, so a prediction can differ from
   ``fitted.predict`` in the sixth digit. See :doc:`../guides/custom_sources` for how to check
   a converted model.

The prediction takes no simulation time. The process adds the sampled
error, rounds to whole minutes and calls ``cb.hold``. When the process
resumes, ``cb.now()`` gives the departure time for the next trip.

Step 3. Compare the two orders on the same days
-----------------------------------------------

.. literalinclude:: ../../tutorial/dispatch_forecast.py
   :pyobject: simulate

Each replication is one morning. We use the same North and South
stop counts for both dispatch orders. The error for North is always
``self.error[0]``, even when North is the second trip. A sequential
draw would assign the first error to whichever route leaves first. North would then
have bad luck in one plan and good luck in the other, and we'd partly be comparing
luck. With an indexed input, a difficult morning at North is difficult in both plans.

We can inspect the predictions for one replication with ``record=True``.

.. code-block:: pycon

   >>> fitted = fit(TRIPS)
   >>> days = simulate(fitted, TRIPS, record=True, replications=4)
   >>> for point in (0, 1):
   ...     calls = days.duration.requests(point, 3)
   ...     print([call.features for call in calls])
   [(18, 13, 0.0), (8, 7, 54.0)]
   [(8, 7, 0.0), (18, 13, 33.0)]

On this morning the van leaves for South at 07:54 if it serves North
first. The two trips take 104 minutes in total, costing €52. Going
to South first saves seven minutes but puts North two minutes past
its deadline. The cost rises to €88.50.

Step 4. Run 10,000 mornings
---------------------------

.. literalinclude:: ../../tutorial/dispatch_forecast.py
   :pyobject: main

.. code-block:: text

   First trip     Late      Cost          95% CI
   North         35.4%     65.34    [64.90, 65.78]
   South         53.3%     69.38    [68.93, 69.84]
   South first minus North first  +4.05 euros (95% CI [+3.73, +4.36])

Only the second trip can be late in this example. Over 10,000
simulated mornings, sending North first reduces the percentage of
mornings with a late return from 53.3% to 35.4%. The paired comparison
estimates a saving of **€4.05 per morning**. The interval measures
Monte Carlo uncertainty for this fit. More replications won't tell
us whether the 20 example trips represent next month's traffic.

.. admonition:: The idea to keep
   :class: idea-to-keep

   When your choice changes what happens next, you can't draw the future in advance.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Feature
     - A number that the model uses to make its prediction, such as the
       departure time.
   * - Prediction during the trial
     - Ask the model while the simulation runs. We need this when a feature
       isn't known beforehand.
   * - Residual
     - A past error of the model: the real duration minus the predicted one.
       Adding one to a prediction makes it realistic.
   * - Indexed input
     - A random number that belongs to a *thing*, here a route, and not to the
       order in which you ask for it.

What you learned
----------------

* Pass the quantities the forecast needs to ``Input.predict``, in the
  order the model was fitted.
* Bind a fitted scikit-learn model with ``cb.inputs.sklearn`` and keep
  the feature names in ``metadata``.
* Use ``IndexedInput`` for a random effect that belongs to a route
  whichever trip goes first.

Where next
----------

The van's model looked at the clock. The next one looks back. In :doc:`rolling_forecast` we
return to the warehouse, and every evening the newest orders go into the forecast for
tomorrow.
