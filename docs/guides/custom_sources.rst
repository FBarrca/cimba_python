Bring a forecast or simulator
=============================

When can you make the prediction?

* **Before the trial.** Use :func:`cimba.inputs.generated` for a path of
  orders, prices or other inputs that the simulated decisions can't affect.
  PyCimba prepares these paths in Python before running the native trials.
* **During the trial.** When a prediction needs current stock, departure
  time or other changing quantities, pass those numbers to ``predict``,
  ``predict_into`` or ``predict_proba``. Use :func:`cimba.inputs.sklearn`
  for a fitted estimator and :func:`cimba.inputs.onnx` for an exported model.
* **In compiled model code.** If the calculation fits in a ``@cb.function``,
  bind the fitted coefficients as parameters or an array. This keeps even
  frequent updates entirely in the native trial.

In :doc:`../tutorial/forecasting`, a statsmodels forecast supplies 28 days
of warehouse orders. In :doc:`../tutorial/joint_forecasting` we draw 20
working days of orders for two depots and give each depot its own column.
In :doc:`../tutorial/dispatch_forecast` each prediction uses the trip's
departure time. In :doc:`../tutorial/rolling_forecast` we train with
skforecast and supply the last two observations to an ONNX input.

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
batch of one. Otherwise it calls ``generate(rng, length)`` once per missing
seed. No inheritance or synthetic reference dataset is required.

.. list-table::
   :header-rows: 1

   * - Method
     - One series
     - Named columns
   * - ``generate``
     - ``(length,)``
     - ``(length, columns)``
   * - ``generate_batch``
     - ``(len(rngs), length)``
     - ``(len(rngs), length, columns)``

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

Extending a generated row
--------------------------

A finite forecast normally uses the default ``on_exhausted="fail"``.
For an open-ended sampler, extension is safe only when the first *n* values
of a longer draw equal a draw of length *n* with the same seed. For example,
centering a draw by its own mean breaks this property.

.. code-block:: python

   class Counts:
       def generate(self, rng, length):
           return rng.poisson(12, size=length)

   source = inputs.generated(Counts(), length=64, prefix_stable=True,
                             on_exhausted="extend", max_length=8192)
   short = source.generate([inputs.trace_rng(42, "check")], 64)[0]
   long = source.generate([inputs.trace_rng(42, "check")], 128)[0]
   np.testing.assert_array_equal(short, long[:64])

PyCimba checks the entire old prefix during a retry and raises if the promise
is broken. ``max_length`` limits the number of positions per column. See
:doc:`../concepts/inputs` for the default and other exhaustion policies.

Predictions during a trial
--------------------------

The van in :doc:`../tutorial/dispatch_forecast` makes two trips. The
second departure time depends on how long the first trip took. At each
departure the compiled process calls
``self.duration.predict(distance, stops, cb.now())``.

Pass a fitted scikit-learn model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Install ``pycimba[sklearn]`` to fit and run the model.

The first three columns in ``TRIPS`` give distance, stops and departure
time. The fourth gives the observed duration. We'll fit a forest in
Python and give it to ``cb.inputs.sklearn``. PyCimba reads the number of
features from the fitted forest and converts it to ONNX once. The
process supplies their values at each departure.

.. code-block:: python

   from sklearn.ensemble import RandomForestRegressor

   import cimba as cb
   from tutorial.dispatch_forecast import TRIPS, Van

   x, minutes = TRIPS[:, :3], TRIPS[:, 3]
   forest = RandomForestRegressor(min_samples_leaf=3, random_state=7).fit(x, minutes)

   van = Van()
   duration = cb.inputs.sklearn(forest)
   van.duration = duration
   van.error = cb.inputs.bootstrap.iid(minutes - forest.predict(x), tag="trip-error")
   van.north_first = cb.sweep(True, False)
   study = cb.Experiment(van, replications=10_000, seed=42)
   result = study.run(workers=4, on_failure="raise")
   print(result[van].cost.compare(a=0, b=1).difference)

The first prediction and sampled error determine when the van returns.
The second prediction uses that return time. Each worker calls ONNX
Runtime directly. The result counts the 40,000 predictions in
``result.meta.predictions.requests``.

To train and simulate separately, save the graph once and pass its path
when setting up the experiment.

.. code-block:: python

   from pathlib import Path

   Path("trip_duration.onnx").write_bytes(duration.onnx_bytes)
   van.duration = cb.inputs.onnx("trip_duration.onnx")

Check the conversion
~~~~~~~~~~~~~~~~~~~~

Keep the feature order used in training. If you fitted a pipeline,
export the entire pipeline so the worker applies the same transformations.
Check the `skl2onnx converter list <https://onnx.ai/sklearn-onnx/supported.html>`_
for each step. Other exporters can also produce graphs that meet the
:func:`cimba.inputs.onnx` tensor requirements.

Compare predictions on representative trips, including departures near
decision thresholds. Here we use the example trips to show the calculation.
Use held-out trips to assess forecast errors for an actual study.

.. code-block:: python

   import numpy as np
   import onnxruntime as ort

   session = ort.InferenceSession(duration.onnx_bytes, providers=["CPUExecutionProvider"])
   name = session.get_inputs()[0].name
   converted = np.array([
       session.run(None, {name: row[None].astype(np.float32)})[0].item()
       for row in x
   ])
   print(np.max(np.abs(converted - forest.predict(x))))

Check whether any change affects a decision. For example, a small
difference in duration can change the rounded return time and the
€40 late charge. A tree can even take a different branch. The numbers
16,777,216 and 16,777,217 have the same ``float32`` representation.
A scaler applied after that conversion cannot distinguish them. One
option is to center the features in double precision before converting
them to the tree's input type. For example, a pipeline can place
``skl2onnx.sklapi.CastTransformer(dtype=np.float32)`` between a
``StandardScaler`` and a tree, and take a ``float64`` row at export.
For a custom conversion, use ``skl2onnx`` directly.

.. code-block:: python

   from sklearn.pipeline import make_pipeline
   from sklearn.preprocessing import StandardScaler
   from sklearn.tree import DecisionTreeRegressor
   from skl2onnx import to_onnx
   from skl2onnx.sklapi import CastTransformer

   fitted_pipeline = make_pipeline(
       StandardScaler(), CastTransformer(dtype=np.float32), DecisionTreeRegressor(random_state=7)
   ).fit(x, minutes)
   graph = to_onnx(fitted_pipeline, x[:1].astype(np.float64), target_opset=18)
   van.duration = cb.inputs.onnx(graph)

Compare the simulation outcomes under the same seeds. See the
`precision example in skl2onnx
<https://onnx.ai/sklearn-onnx/auto_tutorial/plot_ebegin_float_double.html>`_.

Every step of the pipeline must have a converter. If one doesn't,
compute that feature in the model's compiled code and pass it to
``predict``, or refit on features the simulation can supply.

Train with skforecast and run the exported estimator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The warehouse in :doc:`../tutorial/rolling_forecast` uses a random
forest to predict tomorrow's orders. The tutorial's ``forecast_input``
checks the order of the lags and calls
``cb.inputs.sklearn(forecaster.estimator)``. We can save the fitted
forest for use in another simulation.

.. code-block:: python

   from pathlib import Path
   from tutorial.rolling_forecast import HISTORY, fit, forecast_input

   forecaster = fit(HISTORY)
   forecast = forecast_input(forecaster)
   Path("orders.onnx").write_bytes(forecast.onnx_bytes)

The graph expects ``lag_1`` and ``lag_2``, in that order. The
warehouse supplies today's orders and yesterday's orders. To check
the saved graph, replay the first month from the tutorial.

.. code-block:: python

   import cimba as cb
   from tutorial.rolling_forecast import RollingWarehouse, simulate

   warehouse = RollingWarehouse()
   warehouse.forecast = cb.inputs.onnx("orders.onnx", record=True)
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

Only the fitted forest travels in the graph. Keep the latest observed
counts with each warehouse. When starting from a different date, set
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
graph returns. A graph with several output tensors, such as a
classifier's labels and probabilities, selects one with ``output=``.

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

The replay answers each request from the recording, without the graph.
It checks that the trial makes the same requests, including their times
and features. Changing ``size`` here would fail the replay. When
comparing policies that can change the features, keep the graph bound
and reuse the trial seeds. A recorded response to one state needn't be
valid in a different state.

Performance and state
~~~~~~~~~~~~~~~~~~~~~

* Each worker evaluates one feature row per request. Use ``predict_into`` when
  one prediction returns several related values. For example, a model
  with seven outputs can supply a weekly forecast in one call.
* The graph must be deterministic and stateless. PyCimba's seeds don't
  control random operators inside it, so draw errors from a separate
  input.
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
