3. Optimize a weekly ordering rule
==================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** When should the buyer order, and how much?

   **You will learn to**

   * let a child model choose an order before the shop sees demand
   * test 25 rules on the same simulated years
   * search between the grid points with ``cb.Optimization``

   **Builds on** :doc:`history` and :doc:`../optimization`.

The script is :download:`tutorial/retail_policy.py <../../../tutorial/retail_policy.py>`.
Run it from the repository root.

.. code-block:: console

   $ uv run --extra highs --extra optimize --extra stats python -m tutorial.retail_policy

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

The two thresholds travel together in a child model. Sweeping over
whole rules lets us choose exactly which pairs to test. The gap is
the target minus the trigger. Keeping it positive makes every pair
the optimizer tries a valid rule. ``@cb.function`` makes the decision
callable from the shop's process.

.. literalinclude:: ../../../tutorial/retail_policy.py
   :pyobject: Rule

.. literalinclude:: ../../../tutorial/retail_policy.py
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

Give the rules the same calendar
--------------------------------

Attach a negative binomial demand input and a Bernoulli delay input.
``cb.sweep`` varies the child rule. The shop and calendar stay the same.

.. literalinclude:: ../../../tutorial/retail_policy.py
   :pyobject: sources

.. literalinclude:: ../../../tutorial/retail_policy.py
   :pyobject: run

We can check the pairing directly. ``.prefix(i, 0)`` retrieves the
values consumed by rule ``i`` in its first simulated year. We compare
both inputs against the first buyer's inputs. The orders can differ.

.. literalinclude:: ../../../tutorial/retail_policy.py
   :pyobject: compare_orders

Choose candidates with a sweep
-------------------------------

It's one week until the next review. Shipping then takes one more
week 70% of the time or two more weeks 30% of the time. For a starting point, take
the 90th percentile of this mix of two and three weeks of demand.
The 90% comes from the same calculation as part 1, now with €9 lost
and €1 held. Independent negative binomial counts with the same
probability parameter add their shapes.

.. literalinclude:: ../../../tutorial/retail_policy.py
   :pyobject: protection_level

Using average sales gives 59 units. The fitted demand gives 76.
Round 76 to 80 and try triggers from 50 through 100 by tens, with
gaps of 10, 30, 50 and 70. Compare the 24 pairs and the old rule.
Keep the cheapest overall and the cheapest with mean annual fill
of at least 98%. Fill is the fraction of requested units sold.

.. literalinclude:: ../../../tutorial/retail_policy.py
   :pyobject: new_years

.. literalinclude:: ../../../tutorial/retail_policy.py
   :pyobject: tune

Let PyCimba search between grid points
--------------------------------------

Keep the process unchanged. Give the shop one rule and replace its
two parameters with ``cb.decision`` objects. The objective returns
the per-year cost samples so PyCimba can compare candidates on shared
years. The initial candidate is the grid winner.

.. literalinclude:: ../../../tutorial/retail_policy.py
   :pyobject: optimize

Use ``choose_rules`` to put the two searches together. The next two
chapters call it with the same 104 training weeks.

.. literalinclude:: ../../../tutorial/retail_policy.py
   :pyobject: choose_rules

.. code-block:: text

   Protection levels: sales 59, corrected 76
   Old (30, 60), grid (50, 100), 98% screen (70, 120)
   PyCimba search (45, 95), independent fitted-model cost €3,457 over 512 years

**Check.** With the supplied seeds the run finds ``(45, 95)``. Search
has a budget of 180 evaluations among 71 × 61 possible integer pairs.
PyCimba compares the finalists on 512 new years, then estimates the
selected rule on another 512. ``best.apply()`` writes the chosen trigger
and gap back into the child model. The resulting estimate is €3,457
per year under the fitted model.

Read the orders as well as the costs
------------------------------------

The script puts all four rules back on the same 256 training years
with ``compare_orders``. The results are in cases of ten units.

.. code-block:: text

   (30, 60): first six orders [0, 0, 4, 0, 0, 6], cost €4,144, fill 77.35%
   (50, 100): first six orders [0, 6, 0, 0, 0, 8], cost €3,475, fill 93.57%
   (45, 95): first six orders [0, 6, 0, 0, 0, 8], cost €3,464, fill 91.56%
   (70, 120): first six orders [6, 0, 0, 0, 7, 0], cost €3,947, fill 98.41%

In year zero the old buyer waits until the third week to order. The
grid winner and the optimizer both order six cases in week two. They agree on the
first six orders but differ later. On these years, changing the trigger
and target from 50 / 100 to 45 / 95 saves €11 per year and reduces
fill by about two percentage points.

The €3,464 in this comparison and the optimizer's €3,457 estimate
use different draws. We will compare all four rules again on fresh
years in :doc:`decision`.

**Try it.** Pass ``evaluations=60`` to ``optimize`` in ``choose_rules``.
Compare the chosen pair and its independent estimate. Restore the
original budget before the next chapter so the same rules are used.

.. admonition:: The idea to keep
   :class: idea-to-keep

   A rule can use stock and shipments already due. Draw the new
   requests and delivery delay only after it has decided.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Inventory position
     - Stock on the shelf plus outstanding deliveries.
   * - Trigger and target
     - Order below the trigger and aim for the target.
   * - Fill
     - The fraction of requested units the shop sold.

What you learned
----------------

* Sweep entire rules so the trigger and target stay together.
* Use ``cb.decision`` to search over integer triggers and positive gaps.
* Check the chosen rule on years the optimizer did not use for selection.

Where next
----------

In :doc:`replay` the buyers face the shop's actual test year. We know
what sold. Can we tell which rule would have done better?
