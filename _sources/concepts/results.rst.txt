Results and analysis
====================

``run()`` returns an immutable :class:`~cimba.Results`. You read it through the
**same model objects** you configured, so there are no field-name strings, no
flattened paths and no index bookkeeping.

.. code-block:: python

   results = experiment.run()

   results[model].mean_queue          # an Output          -> Samples
   results[model].interarrival        # any input field -> InputRecord
   results[model].queue               # a captured entity  -> Signal
   results[model.station].utilization # any model in the tree works

``results[obj]`` accepts any static model instance in the tree.

Samples: one output across the design
-------------------------------------

A :class:`~cimba.Samples` wraps a read-only NumPy array shaped
``(design points, replications)``:

.. code-block:: python

   samples = results[model].mean_queue
   samples.shape              # (3, 100)
   samples[1, 7]              # design point 1, replication 7
   samples.values             # the underlying ndarray (read-only)
   np.asarray(samples)        # works anywhere NumPy does

Values are ``float64``, even for ``int`` and ``bool`` outputs, so that failed
trials can be masked as ``nan``.

InputRecord: what each input did
--------------------------------

.. list-table::
   :widths: 28 72

   * - ``source``
     - Tuple with one ``describe()`` dict per design point: method,
       parameters, data fingerprints, tag and policy.
   * - ``consumed``
     - The number of sequential draws, or one plus the highest time
       bucket or case index read. An unused field reports zero.
   * - ``extended``
     - ``(points, replications)``: how many times each trial's row was
       regenerated longer.
   * - ``rows(point, replication)``
     - Returns the full trace for recorded data and the prefix for other sources.
   * - ``prefix(point, replication)``
     - Raw values in positional order through the furthest read, including
       skipped positions and wraps. Repeated reads stay at the same position.
   * - ``realization(point, replication)``
     - A reusable trace of that prefix. An additional position fails the trial.
   * - ``requests(point, replication)``
     - Recorded predictions with their simulation times, features
       and values.

Generated paths normally replay with the original seed and generation length.
For an external scenario, ``record=True`` retains the numeric rows instead.
For ``inputs.sklearn``, set ``record=True`` to
inspect or replay predictions. The realization checks that the trial
makes the same requests. See :doc:`inputs` for examples.

Signal: captured histories
--------------------------

For an entity marked with ``capture()`` before the run,
``results[model].entity`` is a :class:`~cimba.Signal`.
``signal.trial(point, replication)`` returns read-only ``(times, values)``
arrays (see :doc:`entities` for what each entity records).

Trial status and failures
-------------------------

A trial that hits an engine error (for example an input that runs out under
``"fail"``, or an invalid operation in model code) is **abandoned**. The
engine cleans up everything it allocated, records a reason, and moves on. One
bad trial never stops the experiment.

.. list-table::
   :widths: 28 72

   * - ``results.failed``
     - ``(points, replications)`` bool array.
   * - ``results.failure_reasons``
     - ``(points, replications)`` string array; empty for successful trials.
   * - ``results.failures()``
     - One record per failure with its original point, replication, seed and reason.
   * - ``results.seeds``
     - ``(points, replications)`` seeds actually used.

Outputs of failed trials are ``nan``. :class:`~cimba.Samples` statistics
omit non-finite observations. Always check
``results.failed.any()``. Pass ``run(on_failure="raise")`` to turn any
failure into a ``TrialsFailed`` exception instead.

Run metadata
------------

``results.meta`` is a read-only mapping (also readable as attributes):

.. list-table::
   :widths: 28 72

   * - ``meta.wall_time``
     - Seconds for the whole run.
   * - ``meta.compile.misses``, ``meta.compile.wall_time``
     - Number of classes compiled during this run and seconds spent
       preparing the selected trees, including compilation.
   * - ``meta.extensions``
     - Total input extensions (reruns).
   * - ``meta.workers``
     - The ``workers`` argument.
   * - ``meta.chunks``
     - Present when replications were processed in several memory chunks.
   * - ``meta.variants``
     - Present when a child model was swept: the number of model trees run.
   * - ``meta.predictions``
     - ``requests``, the number of successful model evaluations, including retries.

Tables
------

``results.to_table()`` returns one dict per trial with the original
``point``, ``replication``, ``seed``, ``failed``, ``reason`` and one column per
output. The column name is the instance path from ``experiment.describe()``
followed by the output name. Two instances of ``Depot`` can therefore have
separate columns ``network.east.stock`` and ``network.west.stock``.
Collection items use ``[i]`` and swept children use ``#i``. These paths stay
the same when rerunning selected trials. The rows can go directly into
``pandas.DataFrame(...)``.

Statistics across replications
------------------------------

For each design point, the replications estimate how the same design
performs under different random draws. Use the core NumPy methods to
summarize the output matrix in one call.

.. code-block:: python

   cost = results[model].cost
   means = cost.mean()
   deviations = cost.std()
   p95 = cost.quantile(0.95)
   summary = cost.summary()
   for point, count in enumerate(summary.count):
       print(point, count, summary.mean[point], summary.std[point],
             summary.standard_error[point], p95[point])

The **sample standard deviation** (divisor ``count - 1``) describes the
spread of individual outcomes. The **standard error** divides that spread
by the square root of the count to estimate uncertainty in the mean.
The **95th percentile** is a value near the high end of observed costs.
Use ``cost.quantile([.05, .5, .95])`` for three rows of quantiles.

A failed replication reduces the count for the affected point. With one
finite replication you can estimate a mean and a quantile. The deviation,
standard error and interval endpoints are NaN. With none, all estimates
are NaN. Check failure reasons before interpreting an estimate. Failures
concentrated in expensive scenarios can bias it downward.

Paired changes
~~~~~~~~~~~~~~

When designs share random numbers, compare the outcomes within each
replication before averaging. A point with a failure can still contribute
to other comparisons.

.. code-block:: python

   change = cost.compare(a=0, b=1)
   print(change.count, change.difference, change.std, change.standard_error)

This is the mean of point 1 minus point 0 over columns where both values
are finite. For example, rows ``[3, 10, NaN]`` and ``[4, 12, 90]`` give
paired differences ``[1, 2]`` and a mean change of 1.5. Subtracting the
two separate means would include the unpaired 90. See :doc:`../guides/comparing`.

Confidence intervals
~~~~~~~~~~~~~~~~~~~~

Install ``pycimba[stats]`` for the optional SciPy dependency. A call to
``confidence_interval`` uses the exact two-sided Student's t critical value
with one fewer degree of freedom than the number of observations or pairs.

.. code-block:: python

   lower, upper = summary.confidence_interval(0.95)  # vectors for point means
   low, high = change.confidence_interval(0.95)      # scalars for a mean change

A 95% confidence interval describes uncertainty in an estimated mean.
Its width typically shrinks as you add independent replications.

Derived metrics and NumPy
~~~~~~~~~~~~~~~~~~~~~~~~~

Arithmetic returns arrays. Wrap a derived matrix in ``cb.Samples`` to use
the same statistics. Direct NumPy reductions keep their usual semantics.

.. code-block:: python

   net = cb.Samples(results[model].revenue - results[model].cost)
   net.mean()                     # one finite mean per point
   np.mean(net)                   # one mean over the raw array, including NaNs
   np.std(net, axis=1, ddof=0)    # population standard deviations by row

Passing **any argument** to ``mean()`` or ``std()`` also selects NumPy's
rules. For example, adding just ``dtype=float`` changes both the shape of
the result and how failed trials are handled.

.. code-block:: python

   cost = cb.Samples([[1, 3, np.nan], [3, 5, 7]])
   cost.mean()                  # array([2., 5.])
   cost.mean(dtype=float)       # nan
   cost.mean(axis=1, dtype=float)  # array([nan,  5.])
   cost.mean().astype(np.float32)  # array([2., 5.], dtype=float32)

For input diagnostics, inspect recorded paths with your own tools as in
:doc:`../guides/input_models`. See :doc:`../migration` for older ``cb.analysis`` code.
