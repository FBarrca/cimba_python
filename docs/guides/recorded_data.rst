Drive a model with recorded data
================================

**Goal:** replace a textbook distribution with values you measured, without
touching the model.

1. Make sure the variability is an input
----------------------------------------

The model must consume the value through an input field.
If it currently draws inline, for example
``cb.hold(cb.random.exponential(2.0))``, move the draw into a field first:

.. code-block:: python

   class Clinic(cb.Model):
       arrival_gap: cb.Input[float] = inputs.dist.exponential(mean=2.0)

       @cb.process
       def arrivals(self):
           while True:
               cb.hold(self.arrival_gap.next())
               ...

Use ``Input`` for a sequence consumed event by event (gaps, durations,
sizes). Use ``Series`` for values tied to calendar time (daily demand, hourly
staffing, weather):

.. code-block:: python

   demand: cb.Series[float] = cb.Series(step=1.0)          # day k = bucket k
   staffing: cb.Series[int] = cb.Series(step=60.0, origin=0.0)

For measurements tied to a case ID, give each case a stable integer position
and look up its value with ``self.work[case_id]``.

.. code-block:: python

   work: cb.IndexedInput[float] = cb.IndexedInput(size=500)

2. Bind the recording
---------------------

.. code-block:: python

   import numpy as np
   from cimba import inputs

   gaps = np.loadtxt("arrival_gaps.csv")
   clinic = Clinic()
   clinic.arrival_gap = inputs.trace(gaps)

The array is copied and fingerprinted, so later changes to ``gaps`` can't
leak into the study.

3. Decide what happens at the end of the data
---------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ``on_exhausted=``
     - Use when…
   * - ``"fail"`` (default)
     - Running out means the study is invalid. The trial fails with a reason
       naming the input and how many values it consumed.
   * - ``"wrap"``
     - The recording is a representative cycle (a typical week) and
       repeating it is acceptable.
   * - ``"end_trial"``
     - The trial should simply stop when the data ends: the ``on_end`` hooks
       run and the trial succeeds, as with ``cb.end_trial()``.

For a ``Series`` fed by a ``"fail"`` trace, PyCimba checks the length against
the window when you create the ``Experiment`` and tells you how many rows are
needed:

.. code-block:: text

   ModelDefinitionError: clinic.demand: trace has 300 rows, needs 365

4. Replay, or resample?
-----------------------

A trace replays one history, and every replication sees the same values.
That's right for **validation** (does the model reproduce last year's
waiting times?), but it gives you one sample of the future, not many. To
estimate variability, **resample** the recording instead. Each replication
gets a new, plausible history with the data's shape:

.. code-block:: python

   def arrivals(rng, n):
       return rng.choice(gaps, size=n)

   clinic.arrival_gap = inputs.generated(
       arrivals, length=1024, prefix_stable=True, on_exhausted="extend")

The trace repeats the same observations across replications. The function
resamples gaps independently using the replication's random stream.
PyCimba can extend resamples up to a configurable ``max_length``.
See :doc:`../concepts/inputs` and :doc:`input_models`.

5. Check what was used
----------------------

.. code-block:: python

   record = results[clinic].arrival_gap
   record.source[0]["method"]
   record.source[0].get("sha256")  # fingerprint for a trace
   record.consumed.max()          # the most values any trial needed
   record.rows(0, 0)              # full reference for a trace
   record.prefix(0, 0)            # values through the last position used
   clinic.arrival_gap = record.realization(0, 0)

The realization is a new fixed trace that fails if the rerun asks for
additional values. For lagged or indexed data, a prefix includes positions
skipped on the way to the furthest read.
