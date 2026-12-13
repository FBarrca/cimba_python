Bring a forecast or simulator
=============================

Use :func:`cimba.inputs.generated` when an external model produces input
paths. Fit the model once in Python, then pass the fitted object or a small
wrapper. PyCimba supplies a NumPy random generator for each distinct trial seed
and asks for values **before** running the native trials. A generator receives
no simulation state. A decision that reacts to the live queue belongs in a
compiled model method.

In :doc:`../tutorial/forecasting`, a statsmodels forecast supplies 28 days
of warehouse orders. In :doc:`../tutorial/joint_forecasting` we draw 20
working days of orders for two depots and give each depot its own column.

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

Recording or regenerating
--------------------------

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
