Input sources: cimba.inputs
===========================

.. module:: cimba.inputs

Use ``cb.inputs`` after ``import cimba as cb``. The examples below use
``from cimba import inputs`` for brevity. See :doc:`../concepts/inputs`
to choose a field and a source.

* To draw values from a distribution, use ``inputs.dist``.
* To replay data, use ``inputs.trace``. To resample it, use ``inputs.bootstrap``.
* To supply your own paths before each trial, use ``inputs.generated``.
* To predict from the running trial, use ``inputs.sklearn`` for a fitted
  estimator or ``inputs.onnx`` for an exported graph.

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

   Bind a fitted scikit-learn estimator or pipeline to a :class:`cimba.Input`.
   Install ``pycimba[sklearn]``. PyCimba uses ``skl2onnx`` once when
   creating the source. Workers run the resulting graph without calling
   Python. Create a new source after refitting.

   .. code-block:: python

      van.duration = inputs.sklearn(fitted)
      warehouse.forecast = inputs.sklearn(forecaster.estimator)
      shop.risk = inputs.sklearn(classifier)

   PyCimba selects the method from the fitted model. You can explicitly
   require ``method="predict"`` or ``method="predict_proba"`` at binding time.

   * For regression, call ``predict(*features)`` for one prediction or
     ``predict_into(array, *features)`` for several targets.
   * For classification, call ``predict_proba(array, *features)`` on a
     ``cb.Input[float]`` with a ``cb.Array[float]`` holding one slot per class in
     ``estimator.classes_`` order. The input returns probabilities.
     Choose the decision threshold in the simulation.

   PyCimba copies ``feature_names_in_`` and classifier ``classes_`` into
   ``metadata["features"]`` and ``metadata["classes"]`` when available.
   Explicit metadata takes precedence for each key. Labels describe
   the original order of the features and probabilities. Changing labels
   does not reorder either array. Inspect the labels with
   ``results[shop].risk.source[0]["metadata"]`` even when recording is off.

   The exporter uses one numeric ``float32`` row of width ``n_features_in_``
   for scikit-learn models. See :ref:`lightgbm-inputs` for LightGBM. Supply the features in training order.
   Every pipeline step needs a converter. Check representative predictions
   near decision thresholds, especially for trees. For other input types or
   conversion options, export the graph yourself and use :func:`onnx`.

   Both factories return the same kind of source. The ``sessions``,
   ``metadata`` and ``record`` options work as described below. Save the
   converted graph with ``Path("model.onnx").write_bytes(source.onnx_bytes)``.
   For a classifier, pass ``output=source.output`` when reloading the graph.

.. function:: onnx(model, *, output=None, sessions=None, metadata=None, record=False)

   .. versionadded:: 0.12

   Bind an exported model to a :class:`cimba.Input`. Each simulation
   worker evaluates one feature row at a time through the ONNX Runtime
   C API on the CPU. Install ``pycimba[sklearn]`` to train, export
   and run models.

   Pass a trusted, self-contained ONNX ``ModelProto``, serialized ``bytes``
   or a file path. PyCimba reads the graph once. Export a new graph and
   bind a new source after refitting. Graphs with external data files
   must be saved with the weights embedded first.

   .. code-block:: python

      van.duration = inputs.onnx("trip_duration.onnx")
      # In the process, at the time the van leaves
      minutes = self.duration.predict(distance, stops, cb.now())

   * The graph must accept one ``float32`` or ``float64`` feature tensor of shape
     ``[F]`` or ``[N, F]``. The number of features ``F`` must be fixed
     and positive. The batch dimension ``N`` must accept one row.
     Pass finite numbers or booleans in training column order. The
     worker converts them to the graph's input type. A :class:`cimba.Array`
     argument passes its elements in order, so ``predict(self.lags, orders)``
     is the same request as ``predict(self.lags[0], self.lags[1], orders)``.
     PyCimba checks the feature count, not the order. Keep the column names
     in ``metadata`` to document what the graph expects.
   * skl2onnx converts to ``float32`` unless told otherwise. Small rounding
     differences are usual, but a tree split can change when a feature
     lies on a threshold. Compare the graph with the fitted estimator on
     representative rows before a study, as the tutorial tests do.
   * Export the complete preprocessing pipeline. In skforecast,
     ``forecaster.estimator`` excludes
     ``transformer_y``, differentiation, window features and exogenous
     transformers. Supply those features yourself or keep them out of
     the forecaster.
   * Select one ``float32`` or ``float64`` output tensor. For a graph with
     several outputs, pass its name as ``output=``. Use ``predict(*features)``
     for a single value. Use ``predict_into(array, *features)`` for a vector
     of shape ``[M]``, ``[1, M]`` or ``[M, 1]``. The array must have length
     ``M``. If the destination is also a feature, as in
     ``self.forecast.predict_into(self.row, self.row)``, the graph and the
     recording both use the original row.
   * For a probability tensor, call ``predict_proba(array, *features)``
     to enforce floating-point storage. A raw graph does not tell
     ``predict_into`` whether a numeric vector represents class probabilities.
   * Use a deterministic, stateless graph. PyCimba's trial seeds do not
     control random operators in the graph. Use a separate input for
     residuals as in :doc:`../tutorial/dispatch_forecast`.
   * Sessions are reused across trials and runs. By default PyCimba uses
     up to one session per worker and limits additional copies to 16 MiB
     of serialized graph data. The memory used by ONNX Runtime can be
     larger. Set ``sessions=1`` to share one session across all workers,
     or pass a positive integer to override the automatic limit. Workers
     can run concurrently in a shared session and always have separate
     input and output buffers.

   PyCimba loads the ONNX Runtime C library from the ``onnxruntime`` wheel.
   Set the environment variable ``CIMBA_ONNXRUNTIME_LIBRARY`` to the path of
   another ``libonnxruntime`` build, version 1.20 or newer, before the first
   call to either factory.

   An invalid graph or unsupported input signature raises :class:`InputError`
   when creating the source. A wrong feature count, non-finite result,
   output size mismatch or runtime error fails the affected trial.

   The source description includes the feature count, ``output`` and
   ``sessions`` settings, SHA-256 digest of the graph and a copy of ``metadata``.
   Set ``record=True`` to inspect requests with
   :meth:`cimba.results.InputRecord.requests` and replay them with
   :meth:`cimba.results.InputRecord.realization`. Recording stores every
   request's features and results. A replay checks the original feature
   types and values before any conversion to the graph's precision.
   It also checks the time, spawned copy, operation, output count and
   output element type.
   Missing, extra or changed requests fail the trial.

   See :doc:`../guides/custom_sources` for scikit-learn conversion with
   ``skl2onnx`` and precision checks. :doc:`../tutorial/rolling_forecast` uses
   the fitted estimator from skforecast with two lags per prediction.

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
