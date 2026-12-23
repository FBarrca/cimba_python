4. Replay the year the buyer actually saw
=========================================

.. admonition:: Your task
   :class: chapter-goals

   Estimate how much the buyer could have saved in weeks 105 to 156.
   Find an assumption that reverses your recommendation.

Start at the right Monday
-------------------------

Week 105 starts with 15 units and nothing due. Starting with the usual
60 units would give both buyers 45 units that the shop never had.

.. literalinclude:: ../../../tutorial/data/retail.csv
   :language: text
   :lines: 1,106-111

Use this starting point once. From then on each buyer carries forward
the consequences of its own decisions. For example, both sell 13 units
in week 105. The old buyer receives 50 units the next Monday and opens
with 52. The proposed buyer receives 80 and opens with 82. Reading 52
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
and supplier calendar for both buyers.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: completions

The function draws a probability inside the appropriate upper tail.
The inverse survival function, ``isf``, turns that probability into a
unit count. We can use the completed ledger to **score** an order after
the year ends. The buyer's rule never reads the completed ledger.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: stress

.. code-block:: console

   $ uv run --extra highs python -m tutorial.retail_replay

.. figure:: ../../static/retail_replay.svg
   :alt: Reusing sales gives a loss of €1,090. Reconstructing missing requests gives
         mean savings of minus €30, plus €243 and plus €505 for the three demand assumptions.
   :width: 100%
   :figclass: forecast-plot

   Each dot is old cost minus new cost. The bars span the middle 90%
   of 512 possible completions of the same year. The top dot has no bar
   because treating sales as all demand leaves nothing to sample.

With the fitted mean of 21.29, the average saving is **€243**. The
middle 90% range from a €221 loss to a €766 saving. Reduce the assumed
mean by 20% for the missing requests and the estimated saving becomes
a €30 loss. Raising it by 20% gives a €505 saving. All three experiments
use the same prices and frozen buying rules.

These are alternative histories consistent with one sales record.
They are **not 512 independent trading years**. More draws refine the
calculation without adding a single observation about lost customers.

Try it
------

Inspect one completion. Check the orders and sales for the first six
weeks in the holdout.

.. code-block:: python

   from tutorial.retail_history import OLD, fit_mean, history
   from tutorial.retail_replay import completions, replay, tune

   train, test = history()
   mean = fit_mean(train["sold"], train["stock"])
   best, _ = tune(mean)
   run = replay(test, [OLD, best], completions(test, mean), draws=4, capture=True)
   for i in (0, 1):
       print(run.wanted.prefix(i, 0)[:6])
       print(run.orders.trial(i, 0)[1][:6])
       print(run.sales.trial(i, 0)[1][:6])

**Check.** Both demand rows agree. The first three requests must be 13,
26 and 20. The fourth must be at least 46. The old buyer's first two
orders are five and zero cases. The new buyer's are eight and zero.

Write down one sentence for finance. Include the estimated annual saving,
the main uncertainty and the next observation you would pay to collect.
Then open :doc:`decision`.
