4. Generate and replay missing demand
=====================================

.. admonition:: Your task
   :class: chapter-goals

   Run three rules on one observed year. Swap a trace for a generated
   input, then recover a single replication to explain a weekly order.

Start at the right Monday
-------------------------

Week 105 starts with 15 units and nothing due. Starting with the usual
60 units would give all three buyers 45 units that the shop never had.

.. literalinclude:: ../../../tutorial/data/retail.csv
   :language: text
   :lines: 1,106-111

Use this starting point once. From then on each buyer carries forward
the consequences of its own decisions. For example, all three sell 13 units
in week 105. The old buyer receives 50 units the next Monday and opens
with 52. Both new rules receive 80 and open with 82. Reading 52
from the ledger again would erase the first decision.

Check the old buyer in two ways
-------------------------------

**Can we reproduce the record?** Feed the recorded sales and transit
times into the old rule. If the shelf was empty, using sales as the
smallest possible demand leaves the right closing stock. Every old order
and sale should match. A real buyer may have overridden the rule. Find
out why before attributing a discrepancy to the simulator.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: replay

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: check_incumbent

.. code-block:: python

   import cimba as cb
   from tutorial.retail_history import OLD, history
   from tutorial.retail_replay import check_incumbent, replay

   _, test = history()
   check_incumbent(test)
   rules = [OLD, (50, 100), (45, 95)]
   capped = replay(test, rules, cb.inputs.trace(test["sold"]))
   print(capped.cost.values[0, 0] - capped.cost.values[:, 0])

**Check.** The current buyer matches the ledger, yet switching rules
appears to lose €1,090 or €1,100. The trace caps every buyer's sales
at what the old buyer could sell. This removes most of the benefit of
carrying extra stock.

**Does a new simulated year look plausible?** Start the same buyer at
15 units with the fitted demand and randomly drawn transit times. In
256 simulated years the middle 90% have between 13 and 23 weeks ending
empty. The held-out ledger has 15. Passing this one check leaves other
questions open. For example, are the empty weeks clustered around a
promotion?

The first check proves that the visible movements reconcile. It cannot
establish the lost-sale bill because customers who left are missing.

What changes when the buyer orders more?
----------------------------------------

Week 109 records zero sales and zero stock. If a different rule had
stock, could it have sold anything? Treating the zero as demand decides
the answer before the simulation starts.

Keep a week's sales unchanged when the old shop had units left. When
it sold out at a stock of 46, sample from the fitted distribution
**conditional on demand being at least 46**. At a stock of zero,
the whole distribution is possible. Use the same reconstructed requests
and supplier calendar for all three buyers.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: completions

SciPy's ``isf`` turns a probability in the appropriate upper tail
into a unit count. ``cb.inputs.generated`` calls the generator with
PyCimba's random stream. ``record=True`` keeps the realized inputs
for inspection. The rule only sees Monday's inventory when ordering.

.. code-block:: python

   import numpy as np
   from tutorial.retail_history import OLD, fit_mean, history
   from tutorial.retail_replay import completions, replay, saving

   train, test = history()
   mean = fit_mean(train["sold"], train["stock"])
   rules = [OLD, (50, 100), (45, 95)]
   paths = replay(test, rules, completions(test, mean), draws=512)
   for i in (1, 2):
       saved = saving(paths, i)
       print(rules[i], round(saved.mean()), np.quantile(saved, [.05, .95]).round())

Subtract each challenger from the current rule in the same column.
The grid saves €243 on average and the optimizer saves €152. The
middle 90% of estimated savings run from −€221 to €766 for the grid
and −€257 to €667 for the optimizer. These are **512 reconstructions
of one year**. Each reconstruction agrees with every observed sale.

Inspect one recorded year
-------------------------

To investigate an order, replay one demand realization with weekly
capture on. This avoids collecting every weekly output in the larger
experiment. The assertion checks that the detailed run reproduces
all three original costs exactly.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: inspect_path

.. code-block:: python

   from tutorial.retail_history import OLD, fit_mean, history
   from tutorial.retail_replay import completions, replay, inspect_path

   train, test = history()
   mean = fit_mean(train["sold"], train["stock"])
   rules = [OLD, (50, 100), (45, 95)]
   paths = replay(test, rules, completions(test, mean), draws=512)
   detail = inspect_path(test, rules, paths, draw=0)
   for i, rule in enumerate(rules):
       print(rule, paths.wanted.prefix(i, 0)[:6])
       print("Cases", detail.orders.trial(i, 0)[1][:6].astype(int).tolist())

**Check.** The first three requests are 13, 26 and 20 for all buyers.
The fourth is at least 46. The optimized buyer orders
``[8, 0, 0, 6, 0, 0]`` cases. Change ``draw`` to 3 and read column
3 with ``.prefix(i, 3)``. Which requests are free to change?

Stress the missing requests
---------------------------

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: stress

.. code-block:: console

   $ uv run --extra highs --extra optimize --extra stats python -m tutorial.retail_replay

.. figure:: ../../static/retail_replay.svg
   :alt: Reusing sales gives a loss of €1,090. Reconstructing missing requests gives
         mean savings of minus €30, plus €243 and plus €505 for the three demand assumptions.
   :width: 100%
   :figclass: forecast-plot

   Each dot shows the current buyer's cost minus the grid rule's
   cost. The bars span the middle 90% of 512 possible completions.

With a 20% lower assumed mean, the grid rule loses €30 and the
optimizer loses €76 on average. A 20% higher mean gives savings of
€505 and €370. All three comparisons use exactly the same rules.

**Try it.** Replace ``completions(test, mean)`` in the first simulation
of 512 paths with ``completions(test, 0.8 * mean)``. Compare the
result to the chart. The sensitivity gives you a concrete reason to
start recording unsuccessful purchase attempts when shelves are empty.
Then open :doc:`decision`.
