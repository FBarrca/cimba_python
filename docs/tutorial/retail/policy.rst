3. Optimize a weekly ordering rule
==================================

.. admonition:: Your task
   :class: chapter-goals

   Sweep 25 rules in one ``cb.Experiment``. Give ``cb.Optimization``
   two integer decisions to search between grid points. Keep the
   last 52 weeks out of both searches.

Write the rule
--------------

The current buyer orders when the **position** (stock plus units already
due) falls below 30. The buyer then aims for 60 units. We write this
rule as ``(30, 60)``. At a position of exactly 30 the buyer waits.

.. literalinclude:: ../../../tutorial/retail_history.py
   :pyobject: order

A position of 16 leaves a gap of 44. Buying five cases covers it.
The ``register_jitable`` decorator lets the same Python function run in
the ledger generator and in PyCimba's compiled process. The expression
with ``PACK - 1`` rounds up to whole cases. There is also
an eight-case limit. For a position of 15, a target of 100 would
require nine cases, so the shop can only order eight.

Put the rule inside PyCimba
---------------------------

Read the :download:`replay script <../../../tutorial/retail_replay.py>`
alongside the :download:`shared store accounting <../../../tutorial/inventory_benchmark.py>`.
The two thresholds travel together in a child model. Sweeping over
whole rules lets us choose exactly which pairs to test. The gap is
the target minus the trigger. Keeping it positive makes every pair
the optimizer tries a valid rule. ``@cb.function`` makes the decision
callable from the shop's process.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: Rule

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: Shop

Read the loop in the order the shop experiences it.

1. Inspect opening stock, a pending shipment and the two thresholds.
2. Place the order. The buyer has seen neither demand nor the new delay.
3. Draw both inputs once, even in a week with no purchase. A slow week
   remains the same calendar week for every rule.
4. Sell what is available. The shop pays for lost units, leftover units
   and any order. Move receipts to the next review. A delayed order
   spends one review in the pending field.

The charge and stock transition live in one function shared with the
four-policy benchmark.

.. literalinclude:: ../../../tutorial/inventory_benchmark.py
   :pyobject: advance

Run two rules on identical weeks
--------------------------------

Attach a negative binomial demand input and a Bernoulli delay input.
``cb.sweep`` varies the child rule. The shop and calendar stay the same.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: sources

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: run

.. code-block:: python

   import numpy as np
   from tutorial.retail_history import OLD, history, fit_mean
   from tutorial.retail_replay import run, sources

   train, _ = history()
   mean = fit_mean(train["sold"], train["stock"])
   years = run([OLD, (50, 100)], *sources(mean), years=256, seed=45, capture=True)
   for field in (years.wanted, years.late):
       np.testing.assert_array_equal(field.prefix(0, 0), field.prefix(1, 0))
   for i in (0, 1):
       print(years.orders.trial(i, 0)[1][:6])
   print(years.cost.mean().round(), years.fill.mean().round(3))

``.prefix(i, 0)`` reads the input consumed by rule ``i`` in year zero.
The two comparisons check that the rules see identical requests and delays.
Their order histories can differ. The annual ``cost`` and ``fill``
outputs give one value per rule and year, even when capture is off.

Choose candidates with a sweep
-------------------------------

A review takes one week and shipping takes one more week 70% of the
time or two more weeks 30% of the time. For a starting point, take
the 90th percentile of this mix of two and three weeks of demand.
The 90% comes from the same calculation as part 1, now with €9 lost
and €1 held. Independent negative binomial counts with the same
probability parameter add their shapes.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: protection_level

Using average sales gives 59 units. The fitted demand gives 76.
Round 76 to 80 and try triggers from 50 through 100 by tens, with
gaps of 10, 30, 50 and 70. Compare the 24 pairs and the old rule.
Keep the cheapest overall and the cheapest with mean annual fill
of at least 98%. Fill is the fraction of requested units sold.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: new_years

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: tune

.. list-table::
   :header-rows: 1

   * - Rule
     - Mean cost, 256 training years
     - Mean annual fill
   * - Current 30 / 60
     - €4,144
     - 77.3%
   * - Grid 50 / 100
     - €3,475
     - 93.6%
   * - Service 70 / 120
     - €3,947
     - 98.4%

Let PyCimba search between grid points
--------------------------------------

Keep the process unchanged. Give the shop one rule and replace its
two parameters with ``cb.decision`` objects. The objective returns
the per-year cost samples so PyCimba can compare candidates on shared
years. The initial candidate is the grid winner.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: optimize

.. code-block:: python

   from tutorial.retail_history import history, fit_mean
   from tutorial.retail_replay import tune, optimize

   train, _ = history()
   mean = fit_mean(train["sold"], train["stock"])
   best, service = tune(mean)
   optimized, result = optimize(mean, best)
   print(best, service, optimized)
   print(round(result.estimate.mean), result.estimate.n)

**Check.** With the supplied seeds the run finds ``(45, 95)``. Search
has a budget of 180 evaluations among 71 × 61 possible integer pairs.
PyCimba compares the finalists on 512 new years, then estimates the
selected rule on another 512. ``best.apply()`` writes the chosen trigger
and gap back into the child model. The resulting estimate is €3,457
per year under the fitted model.

**Try it.** Start the search with ``evaluations=60``. The default
optimizer needs at least 30 evaluations to initialize its population
here. Compare the returned rule and its independent cost estimate.
The search can miss a good pair. The service screen applies only to
the grid search.

Freeze your choices before :doc:`replay`. The next exercises use the
reference pairs above so you can also run each page independently.
