Input sources: cimba.inputs
===========================

.. module:: cimba.inputs

Use ``cb.inputs`` after ``import cimba as cb``. The examples below use
``from cimba import inputs`` for brevity. See :doc:`../concepts/inputs`
to choose a field and a source.

* To draw values from a distribution, use ``inputs.dist``.
* To replay data, use ``inputs.trace``. To resample it, use ``inputs.bootstrap``.
* To supply your own paths before each trial, use ``inputs.generated``.
* To predict from the running trial, use ``inputs.sklearn`` with a fitted
  scikit-learn or LightGBM model.

Predictions require ``Input[T]``. The other sources also work with
``Series[T]`` and ``IndexedInput[T]``. Changing a source reuses the compiled
class. Stream tags must be nonblank strings or ``None``.

Distributions: ``inputs.dist``
------------------------------

Drawn inside the trial on the input's own random stream. Never exhausted.
Numeric parameters may be :func:`cimba.sweep` objects (or ``sweep.map(...)``);
fixed values are validated when the source is built, swept values when the
experiment is created.
Every constructor accepts keyword-only ``tag: str | None = None``. A tag
replaces the input's tree path when deriving its random stream, preserving
draws across renames and moves. Equal tags intentionally share a stream
identity; the default retains path-based seeding.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Function
     - Distribution
   * - ``exponential(mean)``
     - Exponential with the given mean (not rate).
   * - ``erlang(k, mean)``
     - Sum of ``k`` exponentials; overall ``mean``.
   * - ``hypoexponential(means)``
     - Sum of exponentials with the given means (positional list).
   * - ``hyperexponential(means, probabilities)``
     - Mixture of exponentials (positional lists).
   * - ``gamma(shape, scale=1.0)``
     - Gamma; mean ``shape * scale``.
   * - ``weibull(shape, scale=1.0)``
     - Weibull.
   * - ``lognormal(mean=0.0, sigma=1.0)``
     - ``exp(N(mean, sigma))``: parameters of the underlying normal.
   * - ``normal(mean=0.0, sd=1.0)``
     - Normal.
   * - ``logistic(mean=0.0, scale=1.0)``
     - Logistic.
   * - ``cauchy(mode=0.0, scale=1.0)``
     - Cauchy.
   * - ``student_t(df, mean=0.0, scale=1.0)``
     - Location-scale Student *t*.
   * - ``chi_squared(df)``
     - Chi-squared.
   * - ``f_dist(df1, df2)``
     - F.
   * - ``rayleigh(scale)``
     - Rayleigh.
   * - ``pareto(shape, mode=1.0)``
     - Pareto with minimum ``mode``.
   * - ``uniform(low=0.0, high=1.0)``
     - Continuous uniform.
   * - ``triangular(low, mode, high)``
     - Triangular.
   * - ``pert(low, mode, high)``
     - PERT (scaled beta, weight 4).
   * - ``pert_mod(low, mode, high, weight)``
     - Modified PERT with custom weight.
   * - ``beta(a, b, low=0.0, high=1.0)``
     - Beta scaled to ``[low, high]``.
   * - ``bernoulli(p)``
     - 1 with probability ``p``, else 0.
   * - ``binomial(n, p)``
     - Binomial.
   * - ``geometric(p)``
     - Trials until first success (≥ 1).
   * - ``negative_binomial(successes, p)``
     - Failures before ``successes`` successes.
   * - ``poisson(mean)``
     - Poisson.
   * - ``dice(low, high)``
     - Integer uniform on ``low..high`` inclusive.
   * - ``categorical(values, probabilities)``
     - ``values[i]`` with probability ``probabilities[i]`` (positional lists,
       summing to 1).

Integer-valued distributions work well with ``cb.Input[int]``.

Recorded data
-------------

.. function:: trace(data, *, on_exhausted="fail")

   Replay a 1-D array exactly as recorded. ``data`` is copied and
   fingerprinted (SHA-256). ``on_exhausted`` is ``"fail"``, ``"wrap"`` or
   ``"end_trial"``.

Bootstrap resampling: ``inputs.bootstrap``
------------------------------------------

Generated on the host from the trial seed and input stream. Points with the
same source, stream, seed and requested length can share the generated row.
All are prefix-stable and extend transparently.

.. function:: bootstrap.iid(data, *, tag=None, max_length=None)

   Independent draws with replacement. Keeps the marginal distribution and
   drops autocorrelation.

.. function:: bootstrap.stationary(data, *, mean_block, tag=None, max_length=None)

   Sample consecutive blocks with geometrically distributed length and mean
   ``mean_block``, wrapping around the reference.

.. function:: bootstrap.joint(panel, *, mean_block, tag=None, max_length=None)

   Sample the same stationary blocks from every column to preserve dependence.
   Pass a mapping or sequence of equal-length 1-D arrays. Bind ``joint[key]``
   to a field. Iterating over the panel yields the keys.

Predictions during a trial
--------------------------

.. function:: sklearn(estimator, *, method=None, sessions=None, metadata=None, record=False)

   .. versionadded:: 0.12

   Bind a fitted **scikit-learn or LightGBM** model to a :class:`cimba.Input`.
   Use the same function for a regressor, classifier, pipeline or LightGBM
   ``Booster``. Install ``pycimba[sklearn]`` and, for LightGBM, also install
   ``lightgbm``. See :ref:`lightgbm-inputs` for examples.

   .. code-block:: python

      van.duration = inputs.sklearn(regressor)
      warehouse.forecast = inputs.sklearn(forecaster.estimator)
      shop.risk = inputs.sklearn(classifier, record=True)

   PyCimba converts the fitted model once. Each worker evaluates one feature
   row at a time without calling Python. Reuse the source across trials and
   runs. Create a new source after refitting.

   **Calling the model**

   * For one regression target, use ``predict(*features)``.
   * For several targets, use ``predict_into(array, *features)`` with one
     slot per target. If the destination is also a feature, as in
     ``self.forecast.predict_into(self.row, self.row)``, the prediction and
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
     :meth:`cimba.results.InputRecord.requests` and replay it with
     :meth:`cimba.results.InputRecord.realization`. Replay checks the time,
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

External scenarios
------------------

.. function:: generated(generator, *, length=None, columns=None, tag=None, metadata=None, prefix_stable=False, on_exhausted="fail", record=False, max_length=None)

   Return a :class:`ScenarioSource`, or a :class:`ScenarioColumns` mapping
   for an ordered sequence of unique, nonblank column names. Implement
   :class:`ScenarioGenerator` or :class:`BatchScenarioGenerator`. The batch
   method has priority, including during replay with a single RNG. No
   superclass, training data or statistics package is required.

   ``length`` sets the initial horizon and, with ``"wrap"``, the period.
   Omit it for a finite ``Series`` window or an ``IndexedInput`` with a
   declared size. A group uses the largest inferred length. A sequence
   or unbounded series requires an explicit length. A bounded forecast
   may use ``max_length`` to reject excessive requests.

   ``tag`` selects the random stream. By default a group uses its first
   bound field's path. ``metadata`` is copied into the provenance. Include
   a model or dataset version when it matters for reproducibility.

   ``on_exhausted`` accepts ``"fail"``, ``"wrap"`` and ``"end_trial"``.
   Use ``"extend"`` only with ``prefix_stable=True``. PyCimba verifies the
   old prefix when retrying. ``record=True`` keeps the actual generated rows
   in the results. The default regenerates on demand with the same seed,
   stream and requested length. See :doc:`../guides/custom_sources`.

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

Compatibility helpers
---------------------

.. deprecated:: 0.12

   The following fixed-block and intermittent helpers, ``inputs.fitted.*``,
   ``inputs.fit`` and ``FitResult`` are scheduled for removal in 0.13.
   See :doc:`../migration` and :doc:`../guides/input_models` for replacements.
   The native distribution catalogue, IID, stationary and joint resampling
   and diagnostics remain supported.

.. function:: bootstrap.moving_block(data, *, block)

   Concatenate random blocks of ``block`` consecutive values.

.. function:: bootstrap.circular_block(data, *, block)

   Like ``moving_block``, but blocks may wrap around the end of the data.

.. function:: bootstrap.intermittent(data, *, jitter=False)

   Fit a two-state chain to occurrence and resample nonzero sizes.
   Requires at least two nonzero values and one zero.

Fitted time-series models: ``inputs.fitted``
--------------------------------------------

.. deprecated:: 0.12

   Wrap your own model with :func:`generated`. Removal is planned for 0.13.

These separate deterministic **structure** (trend and season) from the
residuals, and generate new series as structure plus resampled or modelled
residuals. Common arguments:

``trend``
   Polynomial degree of the trend (``0`` constant, ``1`` linear, …), ``None``
   for the mean, or ``"auto"`` to choose among 0, 1 and 2 by AICc.
``period``
   Season length in samples, ``None`` for no season, or ``"auto"`` to detect
   one from the periodogram. With a period, structure comes from an STL
   decomposition (``robust=True`` for robust STL); beyond the data, the season
   repeats and the trend extrapolates linearly.
``start``
   Index in the reference series where generated rows begin.
``nonnegative``
   Clip generated values at zero (demand, counts).

.. function:: fitted.residual(data, *, trend=1, period=None, mean_block=None, start=0, nonnegative=False, robust=False)

   Structure plus residuals resampled iid, or with a stationary bootstrap if
   ``mean_block`` is given.

.. function:: fitted.wild(data, *, trend=1, period=None, weights="rademacher", start=0, nonnegative=False, robust=False)

   Wild bootstrap: structure plus each in-sample residual multiplied by a
   random weight (``"rademacher"``, ``"mammen"`` or ``"normal"``). Keeps
   heteroscedasticity. Limited to ``len(data) - start`` values, and fails
   rather than extends beyond that.

.. function:: fitted.sieve(data, *, order=None, trend=None, period=None, start=0, nonnegative=False, robust=False)

   Sieve bootstrap: fit an AR(``order``) model to the residuals (order
   chosen by AIC when ``None``) and regenerate them from resampled
   innovations. Needs at least eight observations.

.. function:: fitted.intermittent(data, *, jitter=False)

   Same as :func:`bootstrap.intermittent`.

Fitting distributions
---------------------

.. deprecated:: 0.12

   Estimate parameters externally and bind ``inputs.dist.*``. Removal is
   planned for 0.13.

.. function:: fit(data, candidates=None)

   Fit candidate distributions by maximum likelihood and return a tuple of
   :class:`FitResult`, best (lowest AIC) first. The default candidates are
   ``dist.exponential``, ``dist.gamma``, ``dist.lognormal``, ``dist.normal``
   and ``dist.weibull``. Candidates the data can't support (for example
   non-positive values for a gamma) are skipped.

.. class:: FitResult

   .. attribute:: source

      The fitted :class:`DistributionSource`, ready to bind.

   .. attribute:: aic
   .. attribute:: ks

      Kolmogorov–Smirnov distance between the data and the fit.

   .. attribute:: log_likelihood

Custom sources
--------------

Use :func:`generated` for a generator that produces paths from a random
stream. Use :func:`row_source` for a custom resampling method when you
also want PyCimba to fingerprint the reference data.

.. function:: row_source(method, data, draw, *, parameters=None, tag=None, prefix_stable=True, max_length=None, length_hint=None, on_exhausted="extend")

   Build a row source from ``draw(rng, length) -> array``. See
   :doc:`../guides/custom_sources` for the contract.

.. function:: trace_rng(seed, tag)

   The ``numpy.random.Generator`` PyCimba would pass to a row source with
   ``tag`` for a trial seed. Useful for testing prefix stability.

Source objects
--------------

All sources have ``describe() -> dict`` (versioned provenance) and an
``on_exhausted`` attribute.

.. class:: DistributionSource

   ``method``, ``parameters`` and optional ``tag``. Built by ``inputs.dist.*``.

.. class:: TraceSource

   ``values`` (read-only), ``fingerprint`` and ``on_exhausted``. Built by
   :func:`trace`.

.. class:: GeneratedRows

   A row source. ``generate(rngs, length)`` returns a
   ``(len(rngs), length)`` array; also has ``prefix_stable``,
   ``max_length``, ``length_hint`` and ``tag``. Built by the bootstrap,
   fitted and :func:`row_source` functions.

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
