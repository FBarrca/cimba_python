3. Choose a rule for Monday morning
===================================

.. admonition:: Your task
   :class: chapter-goals

   Pick two numbers for the buyer. When should the shop order, and how
   much stock should the order aim for? Keep weeks 105 to 156 out of
   this choice.

How long must an order protect us?
----------------------------------

Suppose you order every Monday. After today's review the next opportunity
is one week away. A shipment placed at that next review takes one more
week with probability 0.7 or two more weeks with probability 0.3. You need
a starting estimate of demand across **two or three weeks**.

The weekly estimate from :doc:`history` is 21.29 units. The average over
2.3 weeks is about 49 units. How large could demand be on a busy run of
weeks with a slow delivery?

Use the ratio from :doc:`order` as a starting point. At €9 lost and €1
held it is 9 / (9 + 1) = 0.9. For independent negative binomial counts
with the same probability parameter, the shapes add. Two weeks have
shape 8 and three have shape 12. Weight their probabilities by the
chance of each lead time and find the first level that covers 90% of
the resulting distribution.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: protection_level

Using average recorded sales gives **59 units**. Using fitted demand
gives **76 units**. Neither figure tells us how many cases to buy today.
Some stock is already here, more may be due, orders cost money and the
buyer may skip a week. Even a very high target cannot rescue a customer
who leaves before the truck arrives.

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
whole rules lets us choose exactly which pairs to test.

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

Search, then stop changing the rule
-----------------------------------

Round 76 to the nearest case, or 80 units. Try triggers from 50 through
100 in steps of ten. For each, try gaps of 10, 30, 50 and 70 units from
trigger to target. A large gap spreads the €60 fee over a larger order.
Include the old rule so that a search can leave things alone.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: run

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: new_years

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: tune

Try it
------

Start ``uv run --extra highs python`` from the repository root.

.. code-block:: python

   from tutorial.retail_history import OLD, history, fit_mean, order
   from tutorial.retail_replay import new_years, protection_level, tune

   train, _ = history()
   mean = fit_mean(train["sold"], train["stock"])
   best, service = tune(mean)
   print(protection_level(mean), best, service)
   years = new_years([OLD, best, service], mean, years=256, seed=45)
   print(years.cost.mean().round(), years.fill.mean().round(3))
   print(order(15, *OLD), order(15, *best))

**Check.** The 256 training years select ``(50, 100)`` for cost and
``(70, 120)`` when mean annual fill must also reach 98%. At 15 units,
the old buyer orders five cases and the cost winner orders eight.

.. list-table::
   :header-rows: 1

   * - Rule
     - Mean training cost
     - Mean annual fill
   * - 30 / 60
     - €4,144
     - 77.3%
   * - 50 / 100
     - €3,475
     - 93.6%
   * - 70 / 120
     - €3,947
     - 98.4%

The search allowed a rule to win on those same 256 years. A difference
of €669 in this table is a reason to run the next experiment. It is
too early to promise it to finance. Keep both new rules fixed from here.

Continue to :doc:`replay` to put the cost winner back in the old buyer's shop.
