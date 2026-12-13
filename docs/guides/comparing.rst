Compare scenarios fairly
========================

**Goal:** decide whether design A beats design B, with a confidence interval
on the difference.

The recipe
----------

1. Put the alternatives in **one experiment** as a sweep, if you can.
2. Keep the default ``seeding="common"``.
3. Use :meth:`cimba.Samples.compare` for a paired comparison. Install
   ``pycimba[stats]`` for the optional confidence interval.

.. code-block:: python

   dc.base_stock = cb.sweep(2500.0, 3000.0, 3500.0)
   results = cb.Experiment(network, replications=50,
                           window=cb.Window(duration=360.0), seed=1).run()

   service = results[dc].service_level
   print(results.levels(dc.base_stock))
   print(service.mean())
   change = service.compare(a=0, b=2)
   print(change.count, change.difference, change.standard_error)
   print(change.confidence_interval(.95))

``difference`` is the average of point 2 minus point 0 over ``count``
replications with two finite observations. ``standard_error`` measures
the uncertainty of that average. If the Student's t interval excludes
zero, consider whether the estimated change is large enough to matter.

Why pairing works
-----------------

Under common random numbers, replication *r* sees the same arrivals, the
same demand and the same failures at every design point, because each input
has its own stream keyed by its place in the model. Most of the run-to-run
noise is shared, so it cancels in the difference. Comparing two independent
summaries would carry all of that noise.

Comparing things you can't sweep
--------------------------------

Structure, such as entity capacities, the number of stations or a different
class, can't be swept. Build one model per variant and run each with the
**same seed**. As long as the inputs you want synchronized keep the same path
in both models, they get the same streams. Stack the samples and compare:

.. code-block:: python

   import numpy as np

   rows = []
   for tugs in (8, 10):
       harbor = Harbor(num_tugs=tugs)
       results = cb.Experiment(harbor, replications=20, window=window, seed=7).run()
       rows.append(results[harbor].avg_time_small.values[0])

   change = cb.Samples(np.vstack(rows)).compare(a=0, b=1)
   print(change.difference, change.confidence_interval(.95))

Comparing input models
----------------------

Compare an externally fitted AR(1) model with a stationary bootstrap
using the generator in :doc:`input_models`.

.. code-block:: python

   from tutorial.input_scenarios import Autoregression
   from tutorial.multi_echelon_inventory import stationary

   forecast = inputs.generated(Autoregression(history), length=28, tag="demand")
   shop.demand = cb.sweep(forecast, inputs.generated(stationary(history, 7), length=28, tag="demand"))

If policies change which customer is served first, pair their work with
``self.work[case_id]`` on an ``IndexedInput``. With a sequential source
the first draw belongs to the first service in each policy.

When several inputs must switch together, for example every site's demand
switching from one model to another at once, use **linked** sweeps so you
get 2 design points instead of 2\ :sup:`n`:

.. code-block:: python

   axes = cb.sweeps(*[[joint[str(n)], independent[n]] for n in sites])
   for n, axis in zip(sites, axes):
       network.facilities[n].demand = axis

:doc:`../tutorial/inventory` works through this example.

Many scenarios
--------------

``compare`` handles one pair at a time. For a grid, use ``summary`` for the
overview and ``compare`` against a baseline:

.. code-block:: python

   baseline = 0
   k = service.shape[0] - 1
   for point, level in enumerate(results.levels(dc.base_stock)):
       if point == baseline:
           continue
       change = service.compare(a=baseline, b=point)
       lower, upper = change.confidence_interval(1 - .05 / k)
       print(level, change.difference, (lower, upper))

The Bonferroni correction divides the error budget among the ``k`` comparisons
against the baseline. The optimizer uses the same adjustment for finalists.
