Compare scenarios fairly
========================

Would raising the distribution centre's stock target from 2,500 to 3,500
improve service enough to justify the extra inventory? Suppose the buyer
requires a gain of at least **one percentage point** in mean service at the
centre. Agree on that threshold before running the experiment.

The recipe
----------

1. Put the alternatives in **one experiment** as a sweep, if you can.
2. Keep the default ``seeding="common"``.
3. Use :meth:`cimba.Samples.compare` for a paired comparison. Install
   ``pycimba[stats]`` for the optional confidence interval.

Run this from the repository root with the :doc:`inventory example
<../tutorial/inventory>` and its bundled data. All three designs start with
the same physical inventory. Only the replenishment target changes.

.. code-block:: python

   import cimba as cb
   from tutorial.multi_echelon_inventory import (
       MultiEchelonInventory, bind_history, load_data,
   )

   network = MultiEchelonInventory()
   bind_history(network, *load_data())
   dc = network.facilities[1]
   dc.base_stock = cb.sweep(2500.0, 3000.0, 3500.0)
   results = cb.Experiment(network, replications=50,
                           window=cb.Window(duration=360.0), seed=1).run(on_failure="raise")

   service = results[dc].service_level
   print(results.levels(dc.base_stock))
   print(service.mean())
   change = service.compare(a=0, b=2)
   print(change.count, change.difference, change.standard_error)
   print(change.confidence_interval(.95))

``difference`` is the average of point 2 minus point 0 over ``count``
replications with two finite observations. ``standard_error`` measures
the uncertainty of that average. If fewer than 50 pairs remain, investigate
the missing observations before using the result.

Would you change the target?
----------------------------

Service is a fraction, so one percentage point is 0.01. Compare the whole
95% interval with the buyer's threshold.

.. code-block:: python

   lower, upper = change.confidence_interval(.95)
   if change.count != 50:
       raise ValueError("Check missing pairs before deciding")
   if lower >= 0.01:
       print("The gain clears the buyer's threshold. Check storage capacity.")
   elif upper < 0.01:
       print("The gain falls short. Keep the current target.")
   else:
       print("The evidence is inconclusive. Keep the current target for now.")

Here the current target already fills about 99.95% of demand. Even
perfect service would add only about 0.05 percentage points at that
baseline. The paired interval for the gain runs from about −0.017 to
+0.033 percentage points. Keep the current target and ask the buyer
whether the real problem is service at a particular store.

For **cost**,
the sign reverses. To justify a saving of at least €500 per year, the upper
bound on candidate minus current annual cost must be at most −€500.

If you used these runs to pick a target, freeze that choice. Compare it
with the current target on a fresh set of paired replications using a new
seed and a sample size chosen in advance. A new seed tests the choice
under the same demand model. To check that model against later demand,
reserve a period of observations before fitting it.

Why pairing works
-----------------

In replication *r*, the three targets face the same daily demand path.
A busy year can lower service for both designs. Subtracting within that
year removes some of the shared variation when the outcomes are positively
correlated. The shipment delays use the same stream too, but the fifth
shipment can leave on different days under different policies.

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

   from tutorial.input_models import Autoregression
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
