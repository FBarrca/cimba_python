Migration guide
===============

Upgrading to 0.13
-----------------

**The analysis namespace is gone.** ``cimba.analysis`` and the ``analysis``
extra were deprecated in 0.12. Importing the module now raises an
``ImportError``. Use the replacements in :ref:`migration-statistics` and
drop the extra from your dependencies. If you relied on it for
statsmodels, install statsmodels directly.

**Integers in compiled code are signed.** Levels, lengths, capacities and
integer draws from ``cb.random`` were ``uint64`` and are now ``int64``. You can
drop conversions such as ``int(self.stock.level())``. Check code that relied
on unsigned arithmetic, or on a mix of the two becoming a float. See
:ref:`integers in compiled code <integer-types>`.

**The native ABI is 11.** Rebuild PyCimba if you install it from source.

Package name in 0.12
--------------------

Replace ``cimba`` with ``pycimba`` in your dependencies, including extras
such as ``pycimba[stats]``. Keep using ``import cimba as cb``. Both
distributions provide the same Python module, so remove the old one before
installing PyCimba in the same environment.

.. code-block:: bash

   python -m pip uninstall cimba
   python -m pip install pycimba

Use ``importlib.metadata.version("pycimba")`` or ``cb.__version__`` for the
Python package version. ``cb.engine_version()`` reports the C library's version.

.. _migration-statistics:

Simulation statistics in 0.12
-----------------------------

The standalone ``cb.analysis`` namespace was deprecated in 0.12 and
removed in 0.13. For ``cost = results[model].cost`` use the following
:doc:`Samples methods <concepts/results>`.

.. list-table::
   :header-rows: 1
   :widths: 48 52

   * - 0.11
     - 0.12
   * - ``cb.analysis.summary(cost).mean`` or ``.std``
     - ``cost.mean()`` or ``cost.std()``
   * - ``cb.analysis.summary(cost).n``
     - ``cost.summary().count``
   * - ``summary.lower, summary.upper``
     - ``cost.summary().confidence_interval(.95)``
   * - ``cb.analysis.compare(cost, a=0, b=1)``
     - ``change = cost.compare(a=0, b=1)``
   * - ``change.n``, ``change.lower, change.upper``
     - ``change.count``, ``change.confidence_interval(.95)``
   * - ``check_input``, ``InputCheck`` and ``JointInputCheck``
     - Inspect the actual paths with :doc:`external diagnostics <guides/input_models>`.

The core install provides finite counts, means, sample standard deviations,
standard errors and empirical quantiles. Wrap a derived two-dimensional
array in ``cb.Samples``. Paired comparisons report ``b - a`` using only
columns valid for both points. A single pair gives a difference and NaN
uncertainty.

Install ``pycimba[stats]`` for exact Student's t intervals. ``pycimba[optimize]``
also supplies SciPy. Optimization reports keep their existing fields.

Exporting and rerunning trials
------------------------------

``results.to_table()`` uses the full instance paths from
``experiment.describe()`` for output columns. Update scripts that read
``Depot.stock`` to use paths such as ``network.east.stock`` and
``network.west.stock``. Previously one depot could overwrite the other.

``experiment.only()`` accepts ``(point, replication)`` pairs and records from
``results.failures()``. Flat integer indices still work. Tables now identify
the original trials, while arrays keep the shape ``(selected trials, 1)``.

Inputs in 0.12
--------------

Keep ``Input`` and ``Series`` fields. Bind ``inputs.dist`` for native draws or
``inputs.trace`` for the same precomputed observations in every replication. Use
``cb.IndexedInput[T] = cb.IndexedInput(size=n)`` for stable case IDs.
Change the field only if its access semantics change. Source changes alone
reuse the compiled class.

For replication-specific paths, pass a function ``draw(rng, n)`` to
``inputs.generated(draw)``. Supply ``length=`` for sequences and unbounded
series. See :doc:`concepts/inputs` for examples of all four sources.

When a predictor needs values from a running model, install ``pycimba[sklearn]``
and bind a fitted regressor with ``model.duration = cb.inputs.sklearn(fitted)``.
Use the same call for scikit-learn and LightGBM, including pipelines and
native boosters. Install ``lightgbm`` separately to train with it. For class probabilities
bind ``inputs.sklearn(classifier)`` and call
``self.risk.predict_proba(self.probabilities, *features)``. Declare ``risk`` as
``cb.Input[float]`` and ``probabilities`` as ``cb.Array[float]``. Integer and
Boolean probability storage now fails at compilation. Pass regression features to
``self.duration.predict(*features)``, individually or as a ``cb.Array``.
Use ``predict_into(array, *features)`` for a vector.
The worker evaluates the fitted model locally. Verify predictions
near decision thresholds and bind a new source after refitting. See
:doc:`guides/custom_sources` and :func:`cimba.inputs.sklearn`.

Existing series stay unrestricted. Add ``available_after`` to the
``Series`` declaration to prevent premature reads. See
:doc:`tutorial/rolling_forecast` for a fitted skforecast estimator
that uses each replication's own history. Replaying a recorded
realization requires ``record=True`` and checks the features and timing
of each request.

Upgrading prediction sources from 0.12.0.dev1
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Replace ``cb.inputs.onnx(graph)`` with ``cb.inputs.sklearn(fitted)``.
Pass the original fitted estimator, pipeline or LightGBM booster. A saved
``.onnx`` file, graph object or serialized bytes alone are no longer sufficient.
PyCimba handles conversion and output selection internally. The source's
``onnx_bytes`` and ``output`` attributes have been removed.

Source descriptions now report ``method="sklearn"`` for both libraries and
omit the graph's ``output`` name. The ``sha256`` fingerprint is still available
for comparing converted models.

Prediction calls and recordings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Keep ``next()`` for a single draw and ``fill(array)`` for successive draws.
The 0.12.0.dev1 prediction forms with features still work without warnings.

.. list-table::
   :header-rows: 1
   :widths: 34 36 30

   * - Earlier prediction call
     - Preferred call
     - ``InputRequest.operation``
   * - ``next(*features)``
     - ``predict(*features)``
     - ``"predict"``
   * - ``fill(array, *features)``
     - ``predict_into(array, *features)``
     - ``"predict_into"``
   * - ``predict_proba(array, *features)``
     - Unchanged
     - ``"predict_proba"``

Both spellings in each row produce the same recording. Update filters that
checked for ``"next"`` or ``"fill"``. Vector requests and probability requests
remain distinct even when their arrays have the same size.

When upgrading from source, rebuild the native runtime for ABI 10.
Regenerate prediction recordings made with 0.12.0.dev1. Those recordings
lack the probability flag and output element type that replay now checks.

Input helpers removed in 0.12
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Breaking change.** Remove imports of ``inputs.bootstrap``, ``inputs.fit``,
``inputs.FitResult`` and ``inputs.fitted``. Fit statistical models and choose
resampling rules in application code. Validate the assumptions in each
recipe against your own data before replacing an old fit.

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - Removed entry point
     - Suggested replacement
   * - ``inputs.bootstrap.iid``
     - Pass a function returning ``rng.choice(history, size=n)`` to ``inputs.generated``.
   * - ``inputs.bootstrap.stationary`` and ``stationary_indices``
     - Sample circular blocks with geometric lengths in Python.
   * - ``inputs.bootstrap.joint``
     - Sample aligned rows together and pass ``columns=`` with unique string names.
   * - ``inputs.fit`` and ``FitResult``
     - Fit in SciPy or your own code and pass the estimated parameters to ``inputs.dist.*``.
   * - ``inputs.fitted.residual``
     - Wrap a forecast plus resampled errors in ``inputs.generated``.
   * - ``inputs.fitted.sieve``
     - Fit an autoregression externally and generate paths with resampled innovations.
   * - ``inputs.fitted.wild``
     - Keep residuals at their original positions and randomize their weights in a generator.
   * - ``inputs.bootstrap.moving_block`` and ``circular_block``
     - Generate fixed blocks externally.
   * - ``inputs.bootstrap.intermittent`` and ``inputs.fitted.intermittent``
     - Model occurrence and size in a generator.

See :ref:`bootstrap-recipes`. For sequences or unbounded series pass
``length=1024`` to retain the old initial size. For automatic extension
set ``prefix_stable=True, on_exhausted="extend"`` only when longer draws
preserve every earlier value. Keep the same ``max_length`` and stream tag.
Joint generators default to the first field path, so specify the old
panel's tag explicitly for matching draws. Keep data fixed for replay.
:doc:`guides/custom_sources` covers the single-path and batch contracts.

Other behavior changes
~~~~~~~~~~~~~~~~~~~~~~

* Use a nonblank stream tag. ``None`` uses the field's path. To reproduce an
  older run with an explicit empty tag, save the old values as a trace.
* Use ``record.prefix(p, r)`` for the raw positional prefix or
  ``record.realization(p, r)`` to feed it to a new study. ``rows(p, r)``
  still returns the complete reference for a trace.
* Short finite series use their window to size empirical rows. An extension
  grows to the required position or doubles within a per-source limit.
  Use ``max_length`` to override the default ceiling. A copied input in a
  spawned model only extends its own originating binding.
* ``on_exhausted="end_trial"`` exits scheduled events and lifecycle
  callbacks immediately. Remaining end hooks still run.
* ``analysis.check_input`` now uses the native trial sampler and respects
  distribution stream tags. Its seeded diagnostic samples change from
  0.11. The simulation's distribution streams are unchanged.
* Bound sources and generated rows are validated before use. Replace any
  accidental access through the wrong field type, such as ``series.next()``,
  with the corresponding accessor. Supply finite numeric or boolean arrays.
  Strings, objects and complex numbers are rejected before conversion.

Migrating from 0.6
------------------

Version 0.7 replaces the Python modeling core; the Cimba engine is
unchanged. The old ``cimba.sim`` and ``cimba.bootstrap`` imports raise an
``ImportError`` that points here, so a half-migrated model can't run by
accident. The full guide is
`MIGRATION.md on GitHub <https://github.com/FBarrca/cimba_python/blob/master/MIGRATION.md>`_.
This table covers the most common changes:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - 0.6
     - 0.7
   * - ``import cimba.sim as sim``
     - ``import cimba as cb``
   * - ``sim.Model``, ``Component``, ``Struct``, spawnable processes
     - ``cb.Model`` for everything; ``cb.spawn(Class, ...)`` during a trial
   * - ``sim.Trace`` field and a manual cursor
     - ``cb.Input[T]`` with ``next()``; ``cb.Series[T]`` with ``now()``/``at(t)``
   * - ``random.*`` for arrivals, services, demand
     - an input bound to ``inputs.dist.*``
   * - ``cimba.bootstrap.*(data, length=...)``
     - For 0.12 use ``inputs.generated(draw, length=...)``
   * - ``trace_rng_name``
     - For 0.12 use ``inputs.generated(draw, columns=names)[key]`` or a shared ``tag``
   * - trace arrays passed to ``experiment(field=...)``
     - assign the source on the model object
   * - exhaustion tripwire outputs
     - ``on_exhausted=`` policies. In 0.12, opt into extension for prefix-stable generators.
   * - ``sim.Param``/``Output``/``State``/``FloatState``/``Const``
     - ``cb.Param[T]``, ``cb.Output[T]``, plain annotated ``T``
   * - ``Queue``, opaque ``Store``, ``f2i``/``i2f``, ``Pool``
     - ``Container``, typed ``Store[T]``/``PriorityStore[T]``,
       ``Resource(capacity=n)``
   * - ``Predicate``/``Event``/``Processes`` fields with ``field=``
     - decorated methods referenced directly: ``wait_until(self.ready)``
   * - ``@collect``, an initialization process, ``@function``
     - ``@cb.on_end``, ``@cb.on_start``, ``@cb.function`` (now with
       annotated parameters and dynamic dispatch)
   * - ``model.experiment(**params)``, flattened names, ``{i: v}`` dicts
     - configure objects, then ``cb.Experiment(model, replications=,
       window=, seed=)``
   * - ``exp.trials``, ``exp["x"]``, result namespaces
     - ``results[model].x`` (immutable, object-indexed)
   * - in-trial reports
     - ``Samples`` after the run and ``cb.log`` for tracing
   * - ``model.process_dag()`` with ``to_mermaid()``/``to_dot()``
     - ``cimba.diagrams.process_graph(model)`` (same renderers, plus
       spawned models and inputs); ``cimba.diagrams.structure(model)``

Every tutorial script uses the 0.7 API. :doc:`tutorial/index` is a good way to
relearn the library quickly.
