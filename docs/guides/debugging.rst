Debug a failed trial
====================

**Goal:** find out why trials failed and reproduce one in isolation.

See what failed
---------------

By default the experiment records failures and continues. Each failure
identifies the original trial and gives its seed and reason.

.. code-block:: python

   results = experiment.run()
   failures = results.failures()
   for failure in failures:
       print(failure.point, failure.replication, failure.seed, failure.reason)

Reasons name the input or operation involved, using the canonical path of
the model instance. Outputs of failed trials are ``nan`` and are skipped by
:meth:`~cimba.Samples.summary` and :meth:`~cimba.Samples.compare`.

To stop at the first failed batch, ask for an exception. Its ``failure``
attribute holds the first failed trial in that batch.

.. code-block:: python

   from cimba.experiments import TrialsFailed

   try:
       experiment.run(on_failure="raise")
   except TrialsFailed as error:
       print(error.failure)
       raise

Reproduce one trial
-------------------

Keep the experiment and its inputs unchanged while investigating. Pass
one failure record to ``only`` or select a trial by its zero-based point
and replication. The default is one worker.

.. code-block:: python

   if failures:
       first = failures[0]
       again = experiment.only(trials=[first])
       print(again.failure_reasons[0, 0])
       print(again.to_table()[0])

For example, ``experiment.only(trials=[(1, 2)])`` selects replication 2
at point 1. Its result has shape ``(1, 1)``. The table still reports
point 1 and replication 2. To rerun all failures, pass the whole nonempty
list to ``experiment.only(trials=failures)``.

Watch it with logging
---------------------

Add ``cb.log`` calls to the processes involved (they cost nothing while
disabled), enable them, and rerun the single trial:

.. code-block:: python

   TRACE = 1

   # in the model:
   #     cb.log(TRACE, "next gap", gap)

   cb.set_engine_log_level(TRACE)
   try:
       if failures:
           experiment.only(trials=[failures[0]])
   finally:
       cb.set_engine_log_level(0)

Each line shows the trial index, simulated time, process name, your message
and value.

Typical causes
--------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Symptom
     - Likely cause and fix
   * - ``… exhausted after N values``
     - A trace shorter than the run needs. Use ``on_exhausted="wrap"``,
       a longer recording, a shorter window, or a resampling source.
   * - ``… requested length N exceeds maximum M``
     - Check for a loop or an excessive look-ahead. For a legitimate longer
       run increase ``max_length`` on the source.
   * - ``… source is not prefix-stable``
     - A longer generation changed earlier values. Use a fixed length or
       generate in time order using only the supplied RNG.
   * - ``… generator returned invalid rows``
     - Check the axes, numeric dtype and finiteness of the generated array.
       See :doc:`custom_sources`.
   * - ``ModelDefinitionError`` when creating the experiment
     - A missing parameter, source, field value or reference, a reference
       to a model outside the tree, or a model used twice. The message names
       the path.
   * - ``ModelCompileError`` from ``run()``
     - Unsupported code in a compiled method, or a call to a method that
       isn't a ``@cb.function``. See :doc:`../concepts/compiled_code`.
   * - The run never finishes
     - ``Window.until_idle()`` on a model that always has future events
       (including a spawned process that loops forever). Use a finite
       duration.
   * - Outputs are all ``nan``
     - The ``on_end`` hook didn't set them, or every trial failed.

If the Python process itself crashes (a segmentation fault), run with
``python -X faulthandler`` to see where, and please report it with the model.
