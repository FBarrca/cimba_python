Predictions during a trial
==========================

Some inputs depend on what has already happened in the trial. How long a
trip takes depends on when the van leaves, and the risk of a late repair
depends on how many jobs are already waiting. Those values can't be drawn
before the trial starts, because the state they depend on only exists while
it runs.

Bind a fitted scikit-learn or LightGBM model with
:func:`cimba.inputs.sklearn`. PyCimba converts the fitted model once.
Each simulation worker evaluates the features its trial supplies.

.. contents:: On this page
   :local:
   :depth: 1

Choosing where a prediction comes from
--------------------------------------

A fitted model can supply a forecast before or during a trial. The
decision depends on when its features become available.

* **One forecast shared by every replication.** Compute the values once
  and bind them with :func:`cimba.inputs.trace`.
* **A new forecast path per replication.** Use :func:`cimba.inputs.generated`
  to draw paths in Python before the trials. The :doc:`warehouse example
  <../tutorial/forecasting>` compares policies on the same orders.
* **Features depend on simulated events.** Use :func:`cimba.inputs.sklearn`.
  The :doc:`dispatch example <../tutorial/dispatch_forecast>` predicts
  duration each time a van leaves.

If a short formula describes the relationship, you can implement it in
a ``@cb.function`` with fitted coefficients as parameters. For a known
distribution, see :ref:`input-dist`.

Asking for a prediction
-----------------------

Suppose a fitted model predicts trip duration from distance, number of
stops and departure time. The van supplies the first two features as
parameters and reads the third from the simulation clock when it leaves.

The examples on this page import the repository's ``tutorial`` modules.
Run them from a checkout with ``pycimba[sklearn]`` installed. For a
standalone example, see :ref:`input-sklearn`.

.. code-block:: python

   import cimba as cb
   from tutorial.dispatch_forecast import TRIPS, fit

   fitted = fit(TRIPS)

   class Van(cb.Model):
       km: cb.Param[float] = 18.0
       stops: cb.Param[int] = 3
       duration: cb.Input[float] = cb.inputs.sklearn(fitted)

       @cb.process
       def deliver(self):
           minutes = self.duration.predict(self.km, self.stops, cb.now())
           cb.hold(minutes)

   van = Van()

Binding the fitted estimator on the class converts it once. Each van
uses that default unless you assign another source to ``van.duration``.

* ``predict(*features)`` returns one value.
* ``predict_into(array, *features)`` writes several values in one request.
  For example, ``forecast.predict_into(week, orders, yesterday)`` can
  predict seven days from two features.
* ``predict_proba(array, *features)`` writes one probability per class
  into a reusable ``cb.Array[float]``, in ``classifier.classes_`` order.
  Declare the input as ``cb.Input[float]``. The compiler rejects integer
  and Boolean storage because it would discard fractional probabilities.

Both methods that write to an array return ``None``. The array's length
must equal the number of values the model returns.

The features are **positional**, in the order of the training columns.
Each one can be an ``int``, ``float`` or ``bool``. A ``cb.Array`` passes
its elements in order, so ``predict(self.lags)`` is the same as listing
``self.lags[0]``, ``self.lags[1]`` and so on. That's convenient for a row
of lags. PyCimba checks the number of features against the estimator, but it
can't check their order. ``inputs.sklearn`` copies feature names from
``feature_names_in_`` and class labels from ``classes_`` when available.
For a classifier with labels ``("late", "on_time")``, the **first**
probability is the risk of a late delivery. Check the order in
``results[van].risk.source[0]["metadata"]["classes"]``.
You can supply your own ``features`` and ``classes`` in ``metadata``.

A prediction takes no simulation time and doesn't consume random numbers.
Use a deterministic predictor. To add variation, sample a residual
from a separate input, as in :doc:`../tutorial/dispatch_forecast`.

Fitting and reusing a predictor
-------------------------------

Here ``X`` contains the three training columns in the same order as
the arguments to ``duration.predict``. Install ``pycimba[sklearn]`` to
fit and run the model.

.. code-block:: python

   from sklearn.linear_model import LinearRegression

   X, minutes = TRIPS[:, :3], TRIPS[:, 3]
   fitted = LinearRegression().fit(X, minutes)
   van.duration = cb.inputs.sklearn(fitted, metadata={"features": ("km", "stops", "departure")})

* **Pass the whole pipeline.** If scalers or encoders were fitted with
  the model, pass the pipeline so the worker applies the same steps.
  Steps outside the estimator, such as skforecast's transformers, aren't
  in ``forecaster.estimator``. Either compute those features in the model
  or keep them out of the forecaster (:doc:`../tutorial/rolling_forecast`).
* **Check the conversion.** The example uses float32 features.
  Compare the worker's predictions with the fitted estimator on held-out rows
  (:doc:`../tutorial/rush_orders`). A tree can take a different branch when
  a feature lies exactly on a split.
* **Bind the fitted model.** PyCimba detects whether it is a regressor
  or a classifier. Use ``predict`` for a scalar forecast and ``predict_proba``
  for class probabilities.
* **Bind a new source after refitting.** An existing source keeps a
  snapshot of the fitted model as it was when you created the source.

.. _lightgbm-inputs:

LightGBM models and pipelines
-----------------------------

Install ``lightgbm`` alongside ``pycimba[sklearn]``. Use the same
``cb.inputs.sklearn`` call for a fitted LightGBM model.
For example, to replace the linear forecast in :doc:`../tutorial/parcel_forecast`,
fit the regressor on the morning and afternoon counts for the training days.

.. code-block:: python

   import numpy as np
   import cimba as cb
   from lightgbm import LGBMRegressor
   from tutorial.parcel_forecast import DAYS, Depot, HISTORY

   train, validation = np.split(HISTORY, 2)
   model = LGBMRegressor(n_estimators=50, num_leaves=7, min_child_samples=2,
                         n_jobs=1, verbosity=-1)
   model.fit(train[:, :1], train[:, 1])
   errors = validation[:, 1] - model.predict(validation[:, :1])

   depot = Depot()
   depot.forecast = cb.inputs.sklearn(model)
   depot.error = cb.inputs.generated(lambda rng, n: rng.choice(errors, size=n), length=DAYS)
   weeks = cb.Experiment(depot, replications=32, seed=42).run()[depot]
   print(weeks.cost.mean())

The model predicts from that day's morning count. A separate generated
input supplies one error per afternoon sampled from the validation days. Recompute the
errors after refitting the model.

For a classifier, pass the whole fitted pipeline, including any preprocessing.
For example, this pipeline handles missing arrival times in the training
log with a median imputer.

.. code-block:: python

   import cimba as cb
   from lightgbm import LGBMClassifier
   from sklearn.pipeline import make_pipeline
   from sklearn.impute import SimpleImputer
   from tutorial.delivery_classifier import HISTORY, Van as DeliveryVan, training_rows

   arrivals, failed = training_rows(HISTORY)
   pipeline = make_pipeline(
       SimpleImputer(strategy="median"),
       LGBMClassifier(n_estimators=50, num_leaves=7, n_jobs=1, verbosity=-1),
   )
   pipeline.fit(arrivals, failed)
   route = DeliveryVan()
   route.risk = cb.inputs.sklearn(pipeline)
   routes = cb.Experiment(route, replications=32, seed=42).run()[route]
   print(routes.missed.mean())

Pass the original arrival minute to
``self.risk.predict_proba(self.probabilities, cb.now())``. The worker runs the
preprocessing and the trees together. As in :doc:`../tutorial/delivery_classifier`,
the second probability is the chance of a miss for labels ``False`` and
``True``.

You can also pass a ``lightgbm.Booster`` returned by ``lightgbm.train``.
Use ``predict`` for regression and ``predict_proba`` for classification.
A binary booster supplies both probabilities in class order, even though
its Python ``predict`` returns only the positive-class probability.
A booster alone doesn't include preprocessing from a pipeline.

PyCimba registers the LightGBM converter from ``onnxmltools`` with
``skl2onnx`` when needed. Each step must support ONNX conversion and
the input must be a single numeric feature tensor. Check predictions
near tree splits before using a converted model for decisions.

How it runs
-----------

PyCimba loads ONNX Runtime's C library and gives each worker its own input and
output buffers. Small graphs get a session per worker. Larger graphs share
sessions to limit memory. Each request converts the features, runs the graph
on one row and checks the result before the process continues.

For a deterministic graph, changing the worker count leaves the predictions
unchanged. ``result.meta.predictions.requests`` counts successful graph
evaluations across all attempts, including retries. One vector request counts as
one request regardless of the vector length. Replaying a recording adds
no graph evaluations.

The following errors fail only the trial that made the request.

* The number of features differs from the training feature count.
* A feature or prediction is infinite or NaN.
* A feature exceeds the range of a graph's float32 input.
* A fitted classifier receives a ``predict`` call or a fitted regressor
  receives a ``predict_proba`` call.
* A fitted classifier receives a ``predict_into`` call with an integer or Boolean array.
  The worker checks this when the input is bound to a classifier.
* ``predict`` receives several values or the destination array has
  the wrong length.
* An integer input receives a prediction outside the signed 64-bit range.
* ONNX Runtime reports an error.

A spawned model that shares the input (``cb.spawn(Job, work=self.work)``)
uses the same graph. Its requests appear in the owner's record with a
nonzero ``spawn`` number.

Diagnosing a failed prediction
------------------------------

Read ``result.failure_reasons[point, replication]`` to see which input
failed. For example, a warehouse model trained on three columns might
report one of the following errors.

.. code-block:: text

   warehouse.duration: expected 3 features, received 2. Training order: distance, departure_time, backlog
   warehouse.duration: NaN at feature 2 (backlog)
   warehouse.risk: expected array length 3 for class probabilities, received 2
   warehouse.risk: classifier requires predict_proba(array, *features)

If you call ``next()`` on a predictor, the error suggests a prediction
method. If you call ``predict(...)`` on a sequence, it suggests ``next()``.
Check which source you bound to the field before changing the process.

Feature positions start at zero and count each element of a ``cb.Array``.
PyCimba takes the names from the fitted model when available. For an
unnamed input, you can supply labels at binding time.

.. code-block:: python

   van.duration = cb.inputs.sklearn(
       fitted, metadata={"features": ["km", "stops", "departure"]}
   )

The labels must match the model's feature count to appear in diagnostics.
They describe the training order. PyCimba can't detect two numeric
features passed in the wrong order.

Recording and replay
--------------------

A seed alone can't reproduce a prediction, because the features come from
the trial. Set ``record=True`` to keep each request.

.. code-block:: python

   van.duration = cb.inputs.sklearn(fitted, record=True)
   results = cb.Experiment(van, replications=4).run(on_failure="raise")
   record = results[van].duration
   for call in record.requests(0, 3):
       print(call.time, call.operation, call.features, call.values, call.spawn)

Each :class:`~cimba.inputs.InputRequest` gives the simulation time, the
operation, the features with their types, the returned values and the
spawned copy. The operation is ``"predict"``, ``"predict_into"`` or
``"predict_proba"``.
``record.prefix(p, r)`` flattens the values in request order.
When a trial restarts because another input
needs a longer row, its recording contains only the final attempt.

``record.realization(p, r)`` turns one replication's requests into a source.
Bind it in place of the fitted model to replay the trial without running inference.

.. code-block:: python

   van.duration = record.realization(0, 3)
   replay = cb.Experiment(van).run(on_failure="raise")
   assert replay[van].duration.requests(0, 0) == record.requests(0, 3)

A replay checks the time, spawned copy, operation, feature types and
values, output count and destination type against the next recorded request.
A difference fails the trial with ``replay mismatch at request N``.
For example, replaying a recorded ``predict_into`` through ``predict_proba``
fails even when both arrays have the same length.
Asking for more requests than were recorded, or fewer, also fails it.

Use replay to check changes that should leave the requests unchanged.
In :doc:`../tutorial/rush_orders` a refused customer leaves the shop. Changing
the threshold can change the queue and make the next request differ. To
compare those policies, keep the estimator bound and reuse the seeds.

Recording keeps every request in memory until the results are released.
Leave it off for large studies and turn it on for the replications you want
to inspect.

Provenance
----------

The source description in ``record.source`` reports ``method="sklearn"``
for both scikit-learn and LightGBM. It includes the feature count,
a SHA-256 fingerprint of the converted model and a copy of ``metadata``.
Use metadata to identify a training run or dataset. A replayed realization
reports ``method="prediction.trace"`` and its number of requests.

Further reading
---------------

* :doc:`../tutorial/dispatch_forecast`: a regression at each departure.
* :doc:`../tutorial/rolling_forecast`: skforecast lags supplied from the trial.
* :doc:`../tutorial/rush_orders`: a classifier pipeline, checks, recording
  and replay.
* :ref:`sklearn-simpy-benchmark` compares the two implementations
  on the parcel forecast and delivery classifier.
* :doc:`../guides/custom_sources`: forests, float32 thresholds and
  multi-output models.
* :func:`cimba.inputs.sklearn` describes the supported estimators,
  feature order and recording options.
