Drive a model with recorded data
================================

Use :func:`cimba.inputs.trace` to reproduce a particular day. Use
:func:`cimba.inputs.generated` to sample new days from the observations.
This example runs both with the core package. It asks when the fourth
patient reaches a clinic.

.. _make-sure-the-variability-is-an-input:

Read one gap per arrival
------------------------

Suppose the log contains arrival times in minutes after opening. The
process waits for a **gap** between patients. Convert timestamps to
durations first, including the wait from opening to the first arrival.

.. code-block:: python

   import numpy as np
   import cimba as cb


   class Clinic(cb.Model):
       gap: cb.Input[float]
       fourth_arrival: cb.Output[float]

       @cb.process
       def arrivals(self):
           for patient in range(4):
               cb.hold(self.gap.next())
           self.fourth_arrival = cb.now()


   timestamps = [2, 3, 6, 10]
   gaps = np.diff(timestamps, prepend=0)
   print(gaps)  # [2 1 3 4]

For data indexed by time, such as a staffing level every hour, use
``cb.Series``. For a service time that belongs to a patient even if the
clinic changes the order, use ``cb.IndexedInput`` with a stable integer
ID. See :ref:`field types <input-fields>`.

.. _bind-the-recording:

Replay the observed day
-----------------------

.. code-block:: python

   clinic = Clinic()
   clinic.gap = cb.inputs.trace(gaps)
   fixed = cb.Experiment(clinic, replications=4, seed=7).run()[clinic]
   print(fixed.fourth_arrival[0])  # [10. 10. 10. 10.]

Every replication sees ``2, 1, 3, 4`` in that order. Other random inputs
in a larger model can still vary. PyCimba copies and fingerprints the
trace, so changing ``gaps`` later leaves the recorded day intact.

.. _decide-what-happens-at-the-end-of-the-data:

Decide what a fifth arrival means
---------------------------------

* Keep ``on_exhausted="fail"`` when running out of data invalidates the
  trial. PyCimba reports the input and how many values it used.
* Set ``on_exhausted="wrap"`` for a repeating cycle. Here the next wait
  would be two minutes.
* Set ``on_exhausted="end_trial"`` to stop successfully when the process
  asks for a fifth value. PyCimba runs the ``on_end`` hooks at that point.

For a finite ``Series`` window, PyCimba checks a ``"fail"`` trace's length
when constructing the experiment. A daily series starting at zero needs
365 values for a 365-day window.

.. _replay-or-resample:

Sample new days
---------------

If the gaps are independent and interchangeable, sample with replacement.
PyCimba passes the function a seeded NumPy generator and the number of
values required. The clinic still reads four gaps with ``next()``.

.. code-block:: python

   def arrivals(rng, n):
       return rng.choice(gaps, size=n)


   clinic.gap = cb.inputs.generated(arrivals, length=4)
   sampled = cb.Experiment(clinic, replications=4, seed=7).run()[clinic]
   print(sampled.fourth_arrival[0])

Independent sampling loses the sequence of busy and quiet periods.
See :ref:`bootstrap-recipes` for resampling consecutive observations
or related columns together. If the number of arrivals is unknown, see
:ref:`generated-extension`.

Check what was used
-------------------

Inspect the first replication, then repeat it with a different seed.

.. code-block:: python

   record = sampled.gap
   print(record.source[0]["method"])  # generated
   print(record.prefix(0, 0))

   clinic.gap = record.realization(0, 0)
   replay = cb.Experiment(clinic, seed=99).run()[clinic]
   assert replay.fourth_arrival[0, 0] == sampled.fourth_arrival[0, 0]

The realization freezes the four gaps. A fifth read would fail. PyCimba
normally regenerates the values to recover the prefix. Keep ``gaps`` and
the function unchanged, or set ``record=True`` when binding ``generated``
to save the actual values.
