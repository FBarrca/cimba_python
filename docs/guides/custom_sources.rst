Bring a forecast or simulator
=============================

Choose a source by when you know the values. See
:doc:`../concepts/inputs` for all four sources.

* **A fixed forecast.** Use :func:`cimba.inputs.trace` when all
  replications should see the same point forecasts.
* **A path per replication.** Use :func:`cimba.inputs.generated` for a path of
  orders, prices or other inputs that the simulated decisions can't affect.
  PyCimba prepares these paths in Python before running the native trials.
* **During the trial.** When a prediction needs current stock, departure
  time or other changing quantities, pass those numbers to ``predict``,
  ``predict_into`` or ``predict_proba``. Use :func:`cimba.inputs.sklearn`
  for both scikit-learn and LightGBM models.

For a known distribution, select a :ref:`native sampler <input-distributions>`.
For a small formula you can also bind coefficients as parameters or an
array and implement the calculation in a ``@cb.function``.

In :doc:`../tutorial/forecasting`, a statsmodels forecast supplies 28 days
of warehouse orders. In :doc:`../tutorial/joint_forecasting` we draw 20
working days of orders for two depots and give each depot its own column.
In :doc:`../tutorial/dispatch_forecast` each prediction uses the trip's
departure time. In :doc:`../tutorial/rolling_forecast` we train with
skforecast and pass the last two observations to the fitted estimator.

One path per replication
-------------------------

Suppose you have a point forecast and a sample of centered historical errors
in the same units. The following example assumes the errors are exchangeable.
Use block sampling or another error model when their order matters.

.. code-block:: python

   from dataclasses import dataclass
   import numpy as np
   import cimba as cb
   from cimba import inputs

.. literalinclude:: ../../tutorial/input_scenarios.py
   :language: python
   :start-after: # queried before the experiment.
   :end-before: def compare_sources

.. code-block:: python

   baseline = np.array([12, 12, 12, 10, 15, 18, 19])
   forecast = Forecast(baseline, np.array([-2, -1, 0, 1, 2]))
   shop = Week()
   shop.demand = inputs.generated(
       forecast, tag="demand", metadata={"model_version": "week-8"}
   )
   study = cb.Experiment(shop, window=cb.Window(duration=7), replications=32)
   results = study.run()

For a daily ``Series`` this requests seven values. ``IndexedInput(size=7)``
also requests seven. Pass ``length=`` for a sequential ``Input`` or a series
without a finite window, even if another field in the same group has a known
size. A fixed sequence of predicted means shared by every replication can
also be bound directly with ``inputs.trace(baseline)``.

Return exactly the requested shape, with finite real numeric or boolean
values. PyCimba converts the rows to ``float64`` before binding. Make any
domain-specific decisions such as rounding counts or dealing with negative
demand explicitly.

.. _generated-columns:

Related columns and batches
----------------------------

A job's work and due time often move together. Draw both from one historical
row. Using one generator also keeps these two values paired when different
policies process jobs in different orders.

.. literalinclude:: ../../tutorial/input_scenarios.py
   :language: python
   :start-after: # service time and deadline
   :end-before: # A forecast provider

PyCimba calls ``generate_batch(rngs, length)`` when present, including on a
batch of one. Next it tries the object's ``generate(rng, length)`` method.
Otherwise it calls the function itself once per missing seed. For
``n`` positions, ``k`` named columns and a batch of ``b`` seeds, return
one of these shapes.

.. list-table::
   :header-rows: 1
   :class: input-choices

   * - Generator
     - One series
     - Named columns
   * - Single path
     - ``(n,)``
     - ``(n, k)``
   * - Batch
     - ``(b, n)``
     - ``(b, n, k)``

Column order matches the supplied names. An explicit one-name sequence still
requires a column dimension. Keep the returned replication axis in the order
of ``rngs``. Use each supplied generator independently so a row has the same
values in a batch, in isolation, under a different ``input_memory`` budget
and during replay. The order of ``rngs`` follows the requested seeds and may
differ from result order. Never use global random state or batch position as
an identifier.

With common seeding, points that use the same generator binding, stream and
length can share a row. A joint binding draws every column together, including
when only some are used. The largest inferred field horizon sets the length
for the group. Set a stable ``tag`` to retain the same stream when you rename
the first bound field. Distinct groups should have distinct stream tags.

Recording or regenerating paths
--------------------------------

By default, ``record.prefix(p, r)`` calls the generator again with the same
seed, tag and **original generation length**. Keep the fitted object, its
data and its behavior unchanged. For expensive or mutable external models
pass ``record=True``. Results retain the actual numeric rows for replay
at an additional memory cost. This does not make a stateful or nondeterministic
generator reproducible across separate runs. Use
``record.realization(p, r)`` to bind a particular path to a new study.

.. _generated-extension:

Extending a generated row
--------------------------

A finite forecast normally uses the default ``on_exhausted="fail"``.
For an open-ended sampler, extension is safe only when the first *n* values
of a longer draw equal a draw of length *n* with the same seed. For example,
centering a draw by its own mean breaks this property.

.. code-block:: python

   def counts(rng, n):
       return rng.poisson(12, size=n)

   source = inputs.generated(counts, length=64, prefix_stable=True,
                             on_exhausted="extend", max_length=8192)
   short = source.generate([inputs.trace_rng(42, "check")], 64)[0]
   long = source.generate([inputs.trace_rng(42, "check")], 128)[0]
   np.testing.assert_array_equal(short, long[:64])

PyCimba checks the entire old prefix during a retry and raises if the promise
is broken. ``max_length`` limits the number of positions per column. See
:doc:`../concepts/inputs` for the default and other exhaustion policies.

Predictions during a trial
--------------------------

Each van in :doc:`../tutorial/dispatch_forecast` makes two trips. The
second departure depends on how long the first trip took. On its return
the compiled process calls
``self.duration.predict(distance, stops, cb.now())``.

Pass a fitted scikit-learn model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Install ``pycimba[sklearn]`` to fit and run the model.

The first three columns in ``TRIPS`` give distance, stops and departure
time. The fourth gives the observed duration. We'll fit a forest in
Python and give it to ``cb.inputs.sklearn``. PyCimba reads the number of
features from the fitted forest and converts it once. The
process supplies their values at each departure.

.. code-block:: python

   import numpy as np
   from sklearn.ensemble import RandomForestRegressor

   import cimba as cb
   from tutorial.dispatch_forecast import Dispatch, Rule, TRIPS

   x, minutes = TRIPS[:, :3], TRIPS[:, 3]
   forest = RandomForestRegressor(min_samples_leaf=3, random_state=7).fit(x, minutes)

   dispatch = Dispatch()
   dispatch.duration = cb.inputs.sklearn(forest)
   errors = minutes - forest.predict(x)
   dispatch.error = cb.inputs.generated(lambda rng, n: rng.choice(errors, size=n), tag="trip-error")
   dispatch.rule = cb.sweep(Rule.FIXED, Rule.LONGEST_TRIP)
   study = cb.Experiment(dispatch, replications=10_000, seed=42)
   result = study.run(workers=4, on_failure="raise")
   print(result[dispatch].cost.compare(a=0, b=1).difference)

Each van uses its return time to predict the duration of its next trip.
Two rules, 10,000 replications and four trips give 80,000 predictions. Check
the count with ``result.meta.predictions.requests``.

.. _input-prediction-check:

Check the conversion
~~~~~~~~~~~~~~~~~~~~

Keep the feature order used in training. If you fitted a pipeline,
pass the entire pipeline so the worker applies the same transformations.
Each step needs a converter. If a step is unsupported, compute the
feature in compiled model code or refit on features the simulation can
supply.

For a quick check, record a few trials. Give the same rows to the
fitted estimator and compare the predictions. This checks both rules,
including the actual departure time of each second trip.

.. code-block:: python

   import numpy as np

   dispatch.duration = cb.inputs.sklearn(forest, record=True)
   check = cb.Experiment(dispatch, replications=10, seed=42).run(on_failure="raise")
   record = check[dispatch].duration
   calls = [call for point in (0, 1) for r in range(10)
            for call in record.requests(point, r)]
   expected = forest.predict([call.features for call in calls])
   actual = np.array([call.values[0] for call in calls])
   print(np.max(np.abs(actual - expected)))

A small difference can change the rounded return time and the €40 late
charge. Check predictions near decision thresholds, especially for trees.
The numbers 16,777,216 and 16,777,217 have the same ``float32`` representation.
If the difference matters, subtract a fixed reference value before
training and apply the same subtraction in the process before calling
``predict``. A scaler inside the pipeline sees the converted values.

To check against held-out observations, see :doc:`../tutorial/rush_orders`.

Use a fitted skforecast estimator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The warehouse in :doc:`../tutorial/rolling_forecast` uses a random
forest to predict tomorrow's orders. The tutorial's ``forecast_input``
checks the order of the lags and passes ``forecaster.estimator`` to
``cb.inputs.sklearn``. The warehouse supplies today's
orders and yesterday's orders as ``lag_1`` and ``lag_2``, in that order.
Run the first month from the tutorial to inspect Tuesday's prediction.

.. code-block:: python

   import cimba as cb
   from tutorial.rolling_forecast import HISTORY, RollingWarehouse, fit, forecast_input, simulate

   forecaster = fit(HISTORY)
   warehouse = RollingWarehouse()
   warehouse.forecast = forecast_input(forecaster, record=True)
   orders = cb.inputs.trace([
       32, 30, 18, 19, 27, 22, 26,
       35, 27, 40, 25, 24, 28, 26,
       14, 19, 36, 26, 19, 19, 26,
       29, 30, 24, 27, 20, 27, 23,
   ])
   month = simulate(warehouse, orders, replications=1)
   tuesday = month.forecast.requests(0, 0)[1]
   print(tuesday.features, round(tuesday.values[0], 1))

This prints ``(30, 32) 28.5``. Compare the result with skforecast.
Its ``last_window`` takes observations in time order, starting with
Monday.

.. code-block:: python

   import pandas as pd

   window = pd.Series([32, 30])
   print(round(forecaster.predict(steps=1, last_window=window).iloc[0], 1))

The source holds the fitted forest. Each warehouse holds its own recent
counts. When starting from a different date, set
``warehouse.lags`` to the last two counts before the simulated period,
most recent first.

Several values per request
~~~~~~~~~~~~~~~~~~~~~~~~~~

Suppose a supplier reports the median and 95th percentile of lead time
for several combinations of order size and backlog. Fit one regressor
to both columns. At order time, ``predict_into`` writes both estimates to
a reusable ``cb.Array`` in a single request.

.. code-block:: python

   import cimba as cb
   from sklearn.linear_model import LinearRegression

   conditions = [[20, 0], [20, 15], [50, 0], [50, 15]]  # size, backlog
   days = [[2, 4], [3, 6], [4, 7], [5, 9]]             # median, 95th percentile
   fitted = LinearRegression().fit(conditions, days)

   class Buyer(cb.Model):
       lead_time: cb.Input[float]
       estimates: cb.Array[float] = cb.Array(2)
       size: cb.Param[int] = 50
       backlog: cb.Param[int] = 15
       reserve_days: cb.Output[float]

       @cb.process
       def order(self):
           self.lead_time.predict_into(self.estimates, self.size, self.backlog)
           self.reserve_days = self.estimates[1] - self.estimates[0]

   buyer = Buyer()
   buyer.lead_time = cb.inputs.sklearn(fitted, record=True)
   result = cb.Experiment(buyer).run(on_failure="raise")

The same operation can return an entire seven-day forecast into
``cb.Array(7)``. The array length must match the number of values the
regressor returns. For a classifier, use ``predict_proba`` with one
floating-point entry per class.

Recording a prediction
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   record = result[buyer].lead_time
   call, = record.requests(0, 0)
   assert call.operation == "predict_into"
   assert call.features == (50, 15)
   median, upper = call.values
   buyer.lead_time = record.realization(0, 0)
   replay = cb.Experiment(buyer).run(on_failure="raise")

The replay answers each request directly from the recording.
It checks that the trial makes the same requests, including their times
and features. Changing ``size`` here would fail the replay. When
comparing policies that can change the features, keep the estimator bound
and reuse the trial seeds. A recorded response to one state needn't be
valid in a different state.

Performance and state
~~~~~~~~~~~~~~~~~~~~~

* Each worker evaluates one feature row per request. Use ``predict_into`` when
  one prediction returns several related values. For example, a model
  with seven outputs can supply a weekly forecast in one call.
* Use a deterministic predictor. Draw errors from a separate input so
  the trial seed controls the variation.
* Recording keeps every request's features and values in memory until
  the results are released. Leave it off for large studies.

Existing row sources
--------------------

:func:`cimba.inputs.row_source` remains useful for a single array of observed
data with a custom ``draw(rng, length)`` function. It copies and fingerprints
the reference and records the supplied ``method`` and ``parameters``.
An object that implements the full :class:`cimba.inputs.RowSource` protocol
also binds directly. Its ``generate`` method accepts a **sequence** of RNGs.
The simpler ``inputs.generated`` adapter handles the provenance and the
single-versus-batch distinction for external generators.

The complete examples live in
`tutorial/input_scenarios.py <https://github.com/FBarrca/cimba_python/blob/master/tutorial/input_scenarios.py>`_.
Run them from the repository root with ``python -m tutorial.input_scenarios``.
