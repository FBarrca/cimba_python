.. _input-sources-cimba-inputs:

Input sources in ``cimba.inputs``
=================================

.. module:: cimba.inputs

Use ``import cimba as cb``. A source specifies where an input gets its
values. See :doc:`../concepts/inputs` for a worked example using all four
sources.

.. list-table::
   :header-rows: 1
   :widths: 38 62
   :class: input-choices

   * - What you need
     - Example
   * - :ref:`A native draw <input-distributions>`
     - ``cb.inputs.dist.normal()``
   * - :ref:`A fixed path <recorded-data>`
     - ``cb.inputs.trace([6, 8, 10])``
   * - :ref:`A path per replication <external-scenarios>`
     - ``cb.inputs.generated(draw, length=3)``
   * - :ref:`A live prediction <predictions-during-a-trial>`
     - ``cb.inputs.sklearn(fitted)``

Bind ``dist``, ``trace`` or ``generated`` to :class:`cimba.Input`,
:class:`cimba.Series` or :class:`cimba.IndexedInput`. Bind ``sklearn`` to
:class:`cimba.Input` and supply features with a prediction call. Assign a
source on the model instance before constructing the experiment. You can
sweep compatible sources without recompiling the model.

.. _distributions-inputs-dist:
.. _input-distributions:

``dist`` for native distributions
---------------------------------

Each constructor in ``cb.inputs.dist`` returns a :class:`DistributionSource`.
The native worker draws on demand from the field's random stream. The
source has no length limit.

.. code-block:: python

   import cimba as cb

   gaps = cb.inputs.dist.exponential(mean=2)
   work = cb.inputs.dist.gamma(shape=5, scale=3, tag="service")
   sizes = cb.inputs.dist.categorical([1, 5, 10], [0.6, 0.3, 0.1])

Pass parameters after ``*`` by name. Every constructor also accepts the
keyword ``tag=None``, omitted below. A nonblank tag replaces the field
path when deriving the stream. Equal tags and identical distributions
give the same draws for the same trial seed.

Scalar parameters accept :func:`cimba.sweep` and ``axis.map(f)``.
PyCimba checks fixed values at construction and swept values when it
creates the experiment. The three constructors with array arguments
accept fixed sequences.

.. list-table::
   :header-rows: 1
   :widths: 55 45
   :class: input-choices

   * - Constructor in ``cb.inputs.dist``
     - Interpretation
   * - ``exponential(*, mean)``
     - Mean time between events. For rate λ use ``mean=1 / λ``.
   * - ``erlang(*, k, mean)``
     - Sum of ``k`` exponentials with total mean ``mean``.
   * - ``hypoexponential(means)``
     - Sum of exponentials with the given means.
   * - ``hyperexponential(means, probabilities)``
     - Mixture of exponentials with the given weights.
   * - ``gamma(*, shape, scale=1.0)``
     - Mean ``shape * scale``.
   * - ``weibull(*, shape, scale=1.0)``
     - Weibull shape and scale.
   * - ``lognormal(*, mean=0.0, sigma=1.0)``
     - Mean and standard deviation of the underlying normal.
   * - ``normal(*, mean=0.0, sd=1.0)``
     - Mean and standard deviation.
   * - ``logistic(*, mean=0.0, scale=1.0)``
     - Logistic location and scale.
   * - ``cauchy(*, mode=0.0, scale=1.0)``
     - Cauchy location and scale.
   * - ``student_t(*, df, mean=0.0, scale=1.0)``
     - Student's *t* with location and scale.
   * - ``chi_squared(*, df)``
     - Chi-squared with ``df`` degrees of freedom.
   * - ``f_dist(*, df1, df2)``
     - F with numerator and denominator degrees of freedom.
   * - ``rayleigh(*, scale)``
     - Rayleigh scale.
   * - ``pareto(*, shape, mode=1.0)``
     - Pareto with minimum ``mode``.
   * - ``uniform(*, low=0.0, high=1.0)``
     - Continuous uniform.
   * - ``triangular(*, low, mode, high)``
     - Lower limit, most likely value and upper limit.
   * - ``pert(*, low, mode, high)``
     - PERT with weight 4.
   * - ``pert_mod(*, low, mode, high, weight)``
     - PERT with a custom weight.
   * - ``beta(*, a, b, low=0.0, high=1.0)``
     - Beta scaled to ``[low, high]``.
   * - ``bernoulli(*, p)``
     - 1 with probability ``p``, otherwise 0.
   * - ``binomial(*, n, p)``
     - Successes in ``n`` trials.
   * - ``geometric(*, p)``
     - Trials up to and including the first success.
   * - ``negative_binomial(*, successes, p)``
     - Failures before the requested number of successes.
   * - ``poisson(*, mean)``
     - Count with the given mean.
   * - ``dice(*, low, high)``
     - Uniform integer from ``low`` through ``high`` inclusive.
   * - ``categorical(values, probabilities)``
     - Draw ``values[i]`` with probability ``probabilities[i]``.

For ``categorical`` and ``hyperexponential``, supply a nonnegative probability
for each entry. The probabilities must sum to one. For integer counts use
a field such as ``cb.Input[int]``.

.. _recorded-data:

``trace`` for a fixed path
--------------------------

.. function:: trace(data, *, on_exhausted="fail")

   Return a :class:`TraceSource`. Every replication sees the same sequence
   of values from the beginning. Pass a nonempty one-dimensional array
   or list of finite real numbers or booleans. PyCimba copies the data
   into a read-only ``float64`` array and fingerprints it with SHA-256.

   .. code-block:: python

      import cimba as cb

      trip_log = cb.inputs.trace([12, 18])
      weekly = cb.inputs.trace([8, 9, 8, 9, 12, 6, 4], on_exhausted="wrap")

   On exhaustion, ``"fail"`` fails the trial, ``"wrap"`` repeats the path and
   ``"end_trial"`` ends the trial successfully. A finite ``Series`` window
   requires enough values up front for ``"fail"``. See
   :ref:`exhaustion policies <when-a-finite-source-runs-out>`.

   To draw a new sample of observations per replication, use
   :func:`generated`. See :doc:`../guides/recorded_data` for a comparison.

.. _external-scenarios:

``generated`` for paths prepared in Python
------------------------------------------

.. function:: generated(generator, *, length=None, columns=None, tag=None, metadata=None, prefix_stable=False, on_exhausted="fail", record=False, max_length=None)

   Pass a function ``generator(rng, n)`` that returns exactly ``n`` values.
   PyCimba supplies a seeded NumPy ``Generator`` and runs the function in
   Python before the trial. Use the supplied ``rng`` for all draws.

   .. code-block:: python

      import cimba as cb

      history = [12, 18, 15, 11]

      def trips(rng, n):
          return rng.choice(history, size=n)

      durations = cb.inputs.generated(trips, length=2)

   **Length**

   * For ``cb.Input`` and a ``Series`` without a finite window, pass a
     positive integer ``length``. This also applies to a column in a group.
   * For a finite ``Series``, the default length covers all buckets in the
     window, including warm-up and cool-down. For ``IndexedInput`` it is
     the field's ``size``. A group uses the largest inferred length.
   * An explicit ``length`` sets the initial number of values per column.
     With ``on_exhausted="wrap"``, this is the period.

   **Return values**

   Return finite real numbers or booleans. PyCimba stores them as
   ``float64``. Without ``columns``, return shape ``(n,)`` and bind the
   resulting :class:`ScenarioSource` directly.

   For related series, pass unique, nonblank names in ``columns`` and
   return shape ``(n, len(columns))`` in that order. Even a single named
   column requires shape ``(n, 1)``. The result is a :class:`ScenarioColumns`
   mapping. Bind its members by name.

   .. code-block:: python

      import numpy as np
      import cimba as cb

      jobs = np.array([[1, 4], [3, 10], [4, 12], [8, 24]])

      def sample_jobs(rng, n):
          return jobs[rng.integers(len(jobs), size=n)]

      paths = cb.inputs.generated(sample_jobs, columns=("work", "due"), length=12)
      work = paths["work"]
      due = paths["due"]

   Each sampled row keeps one job's work and deadline together. See
   :ref:`generated-columns` for a complete model and the batch interface.

   **Streams, recording and exhaustion**

   * ``tag`` overrides the stream name. For a group, the default is the
     first bound field's path. Use a stable tag to preserve draws when
     renaming that field.
   * ``metadata`` is copied into the source description. Include a dataset
     or model version to identify the inputs to your function.
   * ``record=True`` retains the generated rows. By default, replay calls
     the generator again with the original seed, stream and length. Keep
     the function and its data unchanged.
   * ``on_exhausted`` accepts the same policies as :func:`trace`. To allow
     ``"extend"``, set ``prefix_stable=True``. A longer draw with the same
     seed must reproduce every earlier value. PyCimba checks this during
     retries. See :ref:`generated-extension`.
   * ``max_length`` limits the number of values per column. The initial
     length must fit within this limit. See :data:`DEFAULT_MAX_LENGTH`.

   An object can provide ``generate_batch(rngs, n)`` or ``generate(rng, n)``.
   PyCimba tries those methods in that order before calling the object
   itself. See :ref:`generator-protocols` for the expected shapes.

.. _predictions-during-a-trial:

``sklearn`` for predictions during a trial
------------------------------------------

.. function:: sklearn(estimator, *, method=None, sessions=None, metadata=None, record=False)

   .. versionadded:: 0.12

   Bind a fitted **scikit-learn or LightGBM** model to a :class:`cimba.Input`.
   Use the same function for a regressor, classifier, pipeline or LightGBM
   ``Booster``. Install ``pycimba[sklearn]`` and, for LightGBM, also install
   ``lightgbm``. See :ref:`lightgbm-inputs` for examples.

   .. code-block:: python

      import cimba as cb
      from sklearn.linear_model import LinearRegression

      fitted = LinearRegression().fit([[0], [12], [24]], [12, 18, 24])
      duration = cb.inputs.sklearn(fitted, record=True)

   Bind the source to a field such as ``duration: cb.Input[float]``.
   PyCimba converts the fitted model once. Each worker evaluates one feature
   row at a time without calling Python. Reuse the source across trials and
   runs. Create a new source after refitting.

   **Calling the model**

   * For one regression target, use ``predict(*features)``.
   * For several targets, use ``predict_into(array, *features)`` with one
     slot per target. If the destination is also a feature, as in
     ``forecast.predict_into(row, row)``, the prediction and
     recording both use the original row.
   * For classification, call ``predict_proba(array, *features)`` on a
     ``cb.Input[float]``. Pass a ``cb.Array[float]`` with one slot per class
     in training order (``estimator.classes_`` when available). Choose the
     decision threshold in the simulation.

   Pass finite numbers or booleans in training order. A :class:`cimba.Array`
   contributes its elements in order, so for a two-element array,
   ``predict(self.lags, orders)`` and
   ``predict(self.lags[0], self.lags[1], orders)`` make the same request.
   PyCimba checks the feature count. It cannot detect swapped columns.

   **Options**

   * ``method`` is inferred. Pass ``"predict"`` to require a regressor or
     ``"predict_proba"`` to require a classifier when binding the source.
   * ``metadata`` adds information to the source description. PyCimba copies
     available feature names and class labels into ``metadata["features"]``
     and ``metadata["classes"]``. Explicit labels take precedence and leave
     the order unchanged. Inspect them with
     ``results[shop].risk.source[0]["metadata"]`` even when recording is off.
   * Set ``record=True`` to inspect each request with
     :meth:`~cimba.results.InputRecord.requests` and replay it with
     :meth:`~cimba.results.InputRecord.realization`. Replay checks the time,
     spawned copy, operation, feature types and values, output count and
     output element type. Missing, extra or changed requests fail the trial.
   * ``sessions`` limits the number of copies of the converted model.
     The default is at most one session per worker with a budget of 16 MiB
     of serialized model data for additional copies. Actual memory use can
     be higher. Pass a positive integer to override the limit, for example
     ``sessions=1`` to share one session. Workers always have separate input
     and output buffers.

   The source description includes ``method="sklearn"`` for both libraries,
   the feature count, session limit, recording setting, a SHA-256 fingerprint
   of the converted model and a copy of the metadata.

   **Conversion and precision**

   Pass the complete preprocessing pipeline. Each step needs a converter.
   In skforecast, ``forecaster.estimator`` excludes transformations such as
   differentiation and window features. Supply those features yourself or
   keep them out of the forecaster. See :doc:`../tutorial/rolling_forecast`.

   Workers receive ``float32`` features. Check representative predictions
   near decision thresholds, especially for trees. Use deterministic
   predictors and draw residuals from a separate input as in
   :doc:`../tutorial/dispatch_forecast`. See :doc:`../guides/custom_sources`
   for a comparison with scikit-learn.

   An unsupported estimator or conversion raises :class:`InputError` when
   creating the source. A wrong feature count, non-finite result, output
   size mismatch or runtime error fails the affected trial.

   PyCimba loads the ONNX Runtime C library from the ``onnxruntime`` wheel.
   Set ``CIMBA_ONNXRUNTIME_LIBRARY`` before the first call to ``inputs.sklearn``
   to select another compatible ``libonnxruntime`` build, version 1.20 or newer.

.. class:: InputRequest

   A recorded prediction with fields ``time``, ``operation``, ``features``,
   ``values`` and ``spawn``. The operation is ``"predict"`` for one value,
   ``"predict_into"`` for a vector or ``"predict_proba"`` for class probabilities.
   Features and values are tuples, even for one prediction.
   ``spawn`` is zero on the original binding and a positive stream number
   on a spawned copy.

.. _custom-sources:

Advanced interfaces
-------------------

.. _generator-protocols:

Generator protocols
~~~~~~~~~~~~~~~~~~~

.. class:: ScenarioGenerator

   .. method:: generate(rng, length)

      Return a finite real numeric or boolean array of shape ``(length,)``
      or ``(length, len(columns))``. Use the supplied NumPy ``Generator``.

.. class:: BatchScenarioGenerator

   .. method:: generate_batch(rngs, length)

      Return ``(len(rngs), length)`` or ``(len(rngs), length, len(columns))``.
      One independent row per supplied RNG, in argument order. The size of
      the batch can change with the memory budget, point selection or cache.

.. class:: ScenarioSource

   A bindable generated series. Its low-level ``generate(rngs, length)``
   returns ``(len(rngs), length)`` for this member.

.. class:: ScenarioColumns

   A read-only mapping from column names to :class:`ScenarioSource` objects.
   All members share one generation request per stream, seed and length.

.. data:: DEFAULT_MAX_LENGTH

   Default extension ceiling of 1,048,576 positions per column. An initial
   row longer than this remains valid and cannot grow further unless you
   supply a higher ``max_length``. The experiment's ``input_memory`` governs
   initial rows and cache space separately.

Low-level row sources
~~~~~~~~~~~~~~~~~~~~~

For most generators, pass a function to :func:`generated`. The
:func:`row_source` adapter also fingerprints a one-dimensional reference
dataset and supports custom sampling methods.

.. function:: row_source(method, data, draw, *, parameters=None, tag=None, prefix_stable=True, max_length=None, length_hint=None, on_exhausted="extend")

   Build a row source from ``draw(rng, length) -> array``. See
   :doc:`../guides/custom_sources` for the contract.

.. function:: trace_rng(seed, tag)

   The ``numpy.random.Generator`` PyCimba would pass to a row source with
   ``tag`` for a trial seed. Useful for testing prefix stability.

.. _source-objects:

Source objects and errors
~~~~~~~~~~~~~~~~~~~~~~~~~

All sources have ``describe() -> dict`` (versioned provenance) and an
``on_exhausted`` attribute.

.. class:: DistributionSource

   ``method``, ``parameters`` and optional ``tag``. Built by ``inputs.dist.*``.

.. class:: TraceSource

   ``values`` (read-only), ``fingerprint`` and ``on_exhausted``. Built by
   :func:`trace`.

.. class:: GeneratedRows

   A row source. ``generate(rngs, length)`` returns a
   ``(len(rngs), length)`` array. It also has ``prefix_stable``,
   ``max_length``, ``length_hint`` and ``tag``. Built by :func:`row_source`.

.. class:: RowSource

   Structural protocol accepted directly at binding. Implement ``describe()``
   and ``generate(rngs, length)`` and provide ``prefix_stable``, ``max_length``,
   ``length_hint``, ``tag`` and ``on_exhausted``. Rows must be finite numeric
   arrays of shape ``(len(rngs), length)``. For a simpler single-RNG interface,
   see :func:`generated`.

.. class:: Source

   The protocol every source implements.

.. exception:: InputError

   Raised for invalid source parameters or data, and for generators that
   return malformed rows.
