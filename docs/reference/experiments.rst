Experiments and results
=======================

.. currentmodule:: cimba

Parameter search
----------------

.. function:: decision(low, high, *, step=None, log=False)
   :no-index:

   Give a scalar ``Param`` an allowed range for optimization, including both
   bounds. The field's annotation determines whether values are real,
   integer or boolean. See :doc:`optimize` for domain rules, linking fields
   and deriving values with ``map``.

.. class:: Optimization(model, *, minimize=None, maximize=None, replications=32, window=None, seed=0)
   :no-index:

   Search for parameter values that minimize or maximize a per-trial
   objective. After search, choose among finalists on fresh trials, then
   estimate that choice on independent trials. See :doc:`optimize` for the
   API and :doc:`../guides/optimizing` for a working recipe.

Sweeps
------

.. function:: sweep(*values)

   Create an independent design axis. Assign it to a ``Param`` field, a
   distribution parameter, an ``Input``/``Series``/``IndexedInput`` field (as a sweep of
   sources), or a child model field (as a sweep of model objects: one model
   tree per option). Independent sweeps cross. A single list argument is
   accepted: ``sweep([a, b, c])``. ``Results.levels`` returns the swept
   values, including the model objects of a model sweep.

   The returned object has ``values`` and one method:

   .. method:: map(function)
      :no-index:

      A new sweep on the **same** axis with ``function`` applied to each
      value.

.. function:: sweeps(*columns)

   Create linked sweeps that share one axis, one per column. All columns
   must have the same, nonzero length. Returns a tuple of sweeps.

.. function:: options(value)

   Return a sweep's tuple of options, or ``(value,)`` for an ordinary value.
   Host-only helper; lists are ordinary values and are not flattened.

Experiment
----------

.. class:: Experiment(model, *, replications=1, window=None, seed=0, seeding="common", seeds=None)

   Snapshot and validate a configured model for running.
   The first execution of a selected tree fixes its entity settings and
   capture requests for later runs of that tree.

   :param model: The root :class:`Model` instance.
   :param replications: Trials per design point (≥ 1).
   :param window: A :class:`Window`; default :meth:`Window.until_idle`.
   :param seed: Base seed of the experiment.
   :param seeding: ``"common"`` (same seed per replication across design
      points) or ``"independent"``.
   :param seeds: Explicit seeds, shaped ``(replications,)`` or
      ``(points, replications)``; overrides ``seed``/``seeding``.
   :raises cimba.schema.ModelDefinitionError: for missing or invalid
      configuration (the message names the instance path).

   .. method:: run(*, workers=None, on_failure="record", input_memory=1 << 30)

      Compile (if needed) and run every trial; return :class:`Results`.

      :param workers: Maximum worker threads. ``None`` uses the engine's core count.
         Each batch starts at most one worker per trial.
      :param on_failure: ``"record"``, or ``"raise"`` to raise
         ``TrialsFailed`` if any trial fails.
      :param input_memory: Byte budget for distinct initial generated rows
         per chunk and for the experiment's row cache. At least one
         replication must fit. Temporary generator arrays, extensions,
         trial blocks and results require additional memory.

   .. method:: only(*, trials, workers=1, on_failure="record", input_memory=1 << 30)

      Rerun selected trials. Pass a nonempty iterable of zero-based
      ``(point, replication)`` pairs, flat indices
      ``point * replications + replication`` or :class:`results.TrialFailure`
      records from :meth:`Results.failures`. These forms can be mixed.
      A failure record supplies its saved seed. Pairs and flat indices
      use the experiment's current seed settings.
      The result has one row per selection and one column, preserving
      order and duplicates. Use local indices such as ``[0, 0]`` to read
      its arrays. Tables and failure reports retain the original coordinates.

   .. method:: describe()

      A list of ``{"instance", "field", "kind", "source"}`` rows.

   .. attribute:: replications
   .. attribute:: window
   .. attribute:: seed
   .. attribute:: seeding

.. class:: Window(warmup=0.0, duration=inf, cooldown=0.0)

   The measurement window of every trial. ``duration`` must be positive.
   An infinite ``duration`` means run until idle, with no warmup or cooldown.

   .. classmethod:: until_idle()

      ``Window()``: run until no events remain, recording from time 0.

Results
-------

.. class:: Results

   Immutable outcome of :meth:`Experiment.run`.

   .. method:: __getitem__(model)

      Results for a static model instance (including every option of a
      model sweep, with ``nan`` outputs where it wasn't selected), with one
      attribute per field:
      :class:`Samples` for outputs, an ``InputRecord`` for all input fields,
      a :class:`Signal` for captured entities.

   .. attribute:: failed

      ``(points, replications)`` bool array.

   .. attribute:: failure_reasons

      ``(points, replications)`` string array.

   .. method:: failures()

      Return a list of :class:`results.TrialFailure` records in result
      order. Successful runs return an empty list. To rerun all failures,
      pass a nonempty list to ``experiment.only(trials=failures)``.

   .. attribute:: seeds

      ``(points, replications)`` uint64 array of trial seeds.

   .. attribute:: meta

      A read-only mapping with attribute access. Times are in seconds.
      Every run reports ``wall_time``, ``workers``, ``compile`` (``misses``,
      ``wall_time``), ``extensions`` and ``native_failed``. Native failures
      include exhausted attempts that were later retried successfully.

      Structural sweeps report ``variants``, the number of selected trees.
      Other runs report ``native_calls``, ``native_wall_time``,
      ``native_cpu_time``, ``host_wall_time`` and ``native_batches``, plus
      ``chunks`` when replications were split. Each batch describes one
      physical call, including calls to retry adjacent exhausted trials.

      Runs with ``inputs.sklearn`` or a recorded prediction trace also report
      ``meta.predictions``. ``requests`` counts successful model
      evaluations, including retried attempts. Each ``predict_into`` or
      ``predict_proba`` call counts as one request regardless of its width. Replayed
      requests are not evaluated, so a replay reports zero.

   .. method:: levels(sweep)

      The sweep's value at each design point, as a tuple.

   .. method:: to_table()

      Return one dict per trial with the original ``point`` and
      ``replication``, plus ``seed``, ``failed``, ``reason`` and one column
      per output. Column names use the instance paths from
      :meth:`Experiment.describe`, for example ``network.depots[0].stock``.

.. py:class:: results.TrialFailure

   An immutable record with the original ``point``, ``replication``, ``seed``
   and failure ``reason``. See :doc:`../guides/debugging`.

.. class:: Samples(values)

   One output across the design. Construct directly from a real numeric
   matrix for a derived metric. Each row is a point, each column a replication.

   .. attribute:: values

      Read-only array of shape ``(points, replications)``. Simulation outputs
      use ``float64`` and failed trials are ``nan``.

   .. attribute:: shape

      The two dimensions of ``values``.

   Supports indexing (``samples[p, r]``), arithmetic and ``numpy.asarray``.
   The summaries below use only finite values. An unavailable estimate is
   ``nan``.

   .. important::

      Passing **any argument** to ``mean`` or ``std`` delegates to NumPy.
      Even ``samples.mean(dtype=float)`` reduces the whole matrix to one
      value and propagates NaNs. To cast the per-point means, use
      ``samples.mean().astype(dtype)``.

   .. method:: mean()

      With no arguments, average the finite replications at each point.
      Equivalent to ``samples.summary().mean``.

   .. method:: std()

      Sample standard deviation per point (``ddof=1``). Requires two values.

   .. method:: quantile(q)

      Linearly interpolated empirical quantiles. A probability in [0, 1]
      returns a vector of length ``points``. A sequence of probabilities
      returns an array of shape ``(len(q), points)``.

   .. method:: summary()

      Return one :class:`SampleSummary` for the entire design.

   .. method:: compare(*, a, b)

      Return a :class:`PairedComparison` of point ``b`` minus point ``a``.
      Use integer row indices. Both observations in a pair must be finite.

.. class:: SampleSummary

   Read-only vectors ``count``, ``mean``, ``std`` (sample standard deviation)
   and ``standard_error`` (sample standard deviation divided by the square
   root of the count). One value suffices for the mean. The last two
   estimates require at least two finite observations.

   .. method:: confidence_interval(confidence=0.95)

      Return ``(lower, upper)`` arrays for the point means. Uses the two-sided
      Student's t critical value with ``count - 1`` degrees of freedom at each
      point. Both bounds are NaN for counts below two. Requires SciPy
      (``pip install "pycimba[stats]"``) and a confidence strictly between 0 and 1.

.. class:: PairedComparison

   Scalar fields ``a``, ``b``, ``count`` (complete pairs), ``difference``
   (mean paired change), ``std`` and ``standard_error``. A single pair gives
   a difference but no estimate of dispersion.

   .. method:: confidence_interval(confidence=0.95)

      Return two floats bounding the mean paired change, using the same
      Student's t calculation and requirements as :meth:`SampleSummary.confidence_interval`.

.. class:: Signal

   A captured entity history.

   .. method:: trial(point, replication)

      Read-only ``(times, values)`` arrays for one trial.

.. py:class:: results.InputRecord

   An input's record in the results.

   .. attribute:: source

      Tuple of read-only descriptions, one per design point. Includes
      the resolved ``stream`` and ``initial_length`` where applicable.
      An input absent from a structural design point has entry ``None``.

   .. attribute:: consumed

      Array of shape ``(points, replications)``. Counts successful sequential
      draws, or one plus the highest bucket or index read. Zero if unused.
      Predictions count returned values. A seven-day forecast from one
      ``predict_into`` request contributes seven to ``consumed``.

   .. attribute:: extended

      ``(points, replications)`` extensions per trial.

   .. method:: prefix(point, replication)

      Return the read-only raw values up to ``consumed``, including skipped
      positions and any wraps. Repeated lookups add no entries. This is a
      positional prefix, so it does not encode the order of reads.
      For recorded predictions, values are flattened in request order.

   .. method:: requests(point, replication)

      Return an immutable tuple of successful predictions. Each
      :class:`cimba.inputs.InputRequest` gives the simulation time, operation,
      features, returned values and spawned binding number. Requires
      ``record=True`` on ``inputs.sklearn``, or a replayed realization.

   .. method:: realization(point, replication)

      Return the prefix as a reusable trace. Rebinding a sparse or empty
      realization is valid. Asking for an additional position fails the
      trial. Reuse all relevant inputs and seeds to reproduce a full trial.
      A recorded prediction checks the time, operation, feature types and
      values, output width and type, spawned binding and total number of requests.
      A mismatch fails the trial. Replay never evaluates the fitted model.

   .. method:: rows(point, replication)

      Return a read-only array. Distributions and generated inputs replay
      the consumed prefix. Traces return the entire reference array.
      An input absent from this design point raises ``KeyError``.
      For :func:`cimba.inputs.sklearn`, set ``record=True`` to use ``rows``,
      ``prefix``, ``requests`` and ``realization``. For :func:`cimba.inputs.generated`,
      ``record=True`` stores the rows so replay can use them directly.

Errors
------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Exception
     - Raised when
   * - ``cimba.schema.ModelDefinitionError``
     - the configured model is incomplete or inconsistent (at
       ``Experiment(...)``).
   * - ``cimba.experiments.run.ExperimentConfigError``
     - run settings are invalid (replications, window, seeds, memory).
   * - ``cimba.compiler.ModelCompileError``
     - a model method can't be compiled; the message gives ``file:line``.
   * - ``cimba.experiments.TrialsFailed``
     - a trial failed with ``on_failure="raise"``. The exception's
       ``failure`` attribute identifies the first failed trial in that batch.
   * - ``cimba.inputs.InputError``
     - a source has invalid parameters or data.
   * - ``cimba.modeling.NotInCompiledCode``
     - a compiled-only call is made on the host.
   * - ``TypeError``
     - an assignment of the wrong kind (for example a sweep on a plain field).
