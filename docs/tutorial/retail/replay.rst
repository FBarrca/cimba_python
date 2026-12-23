4. Generate and replay missing demand
=====================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** Would a different rule have saved money last year?

   **You will learn to**

   * start every buyer at the same recorded stock position
   * generate requests consistent with the sales ledger
   * replay a single recorded trial to explain an order

   **Builds on** :doc:`policy`.

The script is :download:`tutorial/retail_replay.py <../../../tutorial/retail_replay.py>`.
Run it from the repository root.

.. code-block:: console

   $ uv run --extra highs --extra optimize --extra stats python -m tutorial.retail_replay

The program calls ``choose_rules(train)`` from :doc:`policy`. It keeps
the current, grid and optimized rules fixed while changing what we
assume customers wanted in the last 52 weeks.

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

Now check how often the old buyer ends a week empty on random
calendars. Also try using the sales column as every buyer's demand.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: check_baseline

.. code-block:: text

   Old rule: 15 weeks empty, simulated 5th to 95th percentiles 13 to 23
   Using sales as demand (50, 100): saving -€1,090
   Using sales as demand (45, 95): saving -€1,100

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

Change the demand assumption
----------------------------

Keep orders driven by the same rules. Try a lower mean, the fitted
mean and a higher mean for the missing requests. Each run produces 512
possible completions of the same ledger. A positive saving means the
challenger costs less.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: stress

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: saving

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: compare_replays

Here are the two lines for the fitted mean.

.. code-block:: text

   Mean 21.29 (50, 100): saving €243, middle 90% -€221 to €766
   Mean 21.29 (45, 95): saving €152, middle 90% -€257 to €667

Both challengers save money on average. Both can also lose money.
The ranges describe **512 reconstructions of one year**. Each
reconstruction agrees with every observed sale. Collecting more
draws cannot tell us which requests customers actually made.

Inspect one recorded year
-------------------------

To investigate an order, replay one demand realization with weekly
capture on. This avoids collecting every weekly output in the larger
experiment. The assertion checks that the detailed run reproduces
all three original costs exactly.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: inspect_path

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: show_weekly_orders

.. code-block:: text

   Requests: [13, 26, 20, 53, 8, 15]
   (30, 60): first six orders [5, 0, 4, 0, 6, 0]
   (50, 100): first six orders [8, 0, 0, 7, 0, 0]
   (45, 95): first six orders [8, 0, 0, 6, 0, 0]

The first three requests are fixed by the ledger. In week 108 the
old buyer sold all 46 available units. This draw gives 53 requests.
On that Monday the grid buyer orders seven cases, while the optimized
buyer orders six. Neither order can supply a customer that same day.

**Try it.** Change the default ``draw`` in ``show_weekly_orders`` to 3
and rerun the script. Which requests changed? Why are the first three
unchanged? The assertion in ``inspect_path`` checks the detailed replay
against that exact column of the larger experiment.

Would the conclusion survive a different mean?
----------------------------------------------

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

.. admonition:: The idea to keep
   :class: idea-to-keep

   Each replay must reproduce what the old shop could sell while
   allowing another buyer to serve customers the old shop missed.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Conditional demand
     - Requests consistent with what the old buyer had in stock and sold.
   * - Realization
     - The particular input values drawn in one replication.

What you learned
----------------

* Use a trace for the shipping calendar and a generated input for requests.
* Record the generated input and call ``.realization()`` to inspect one year.
* Check how sensitive the saving is to demand on sold-out weeks.

Where next
----------

In :doc:`decision` we open the synthetic answer key, check the
reconstruction and compare costs on new years.
