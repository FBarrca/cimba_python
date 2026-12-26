6. How many days should a shipment cover?
=========================================

Suppose the depot wants one loading rule for all 35 suppliers. It can cover
one to seven calendar days of planned use and add zero to six reserve containers
per stop. We chose these bounds for this experiment.

The dispatcher still works from the July 12 requirements. We vary the releases
and usage in the simulation. Keeping the forecast fixed isolates the effect of
the loading rule. A forecast fitted to the July 13 revision would give a
dispatcher on July 12 information from the future.

Choose a rule on two plans
--------------------------

The July 13 scenario has no depot release on the first day. With empty initial
stocks and evening arrivals, the suppliers need substitutes for both of the
first two mornings. That accounts for 120 substitutes before a delivery can help.
At 201 per substitute, every rule starts with a cost of 24,120 in this replay.
If we compare total costs alone, that fixed charge can dominate the choice
between scenarios. We want to know how much the rule itself can change.

Instead, measure **regret**. For each scenario, subtract the cost of the
cheapest rule in that scenario from the cost of the rule under consideration.
Choose the rule with the smallest worst regret. This measures how much we give
up by committing to one rule before we know which plan will describe operations
better. It requires no probabilities for the two plans.

.. literalinclude:: ../../../tutorial/renault_search.py
   :pyobject: costs

Each pair of integer settings becomes a candidate for ``cb.Optimization``.
With only 49 pairs, ``evaluate`` can score all of them in one batch per plan.
A single replication suffices because the flows in each replay are fixed.
Running the same plan under more random seeds would supply no new evidence.

.. literalinclude:: ../../../tutorial/renault_search.py
   :pyobject: tune

The table shows the leading three rules, the baseline and the rule that
costs least on July 12. Costs cover all 19 days. Ties favor shorter cover,
then a smaller reserve.

.. csv-table::
   :header: "Days", "Reserve", "July 12 cost", "July 13 cost", "Worst regret"

   4, 0, 27091, 76427, 2190
   3, 0, 32611, 79172, 7710
   2, 0, 35671, 83472, 10770
   1, 0, 45326, 93611, 20425
   7, 0, 24901, 106023, 29596

Seven days wins on July 12. On July 13 it costs 106,023 − 76,427 = 29,596
more than four days. Four days gives up just 27,091 − 24,901 = 2,190 on
July 12. The search therefore selects **four days with zero reserve**.
This conclusion applies to these 49 settings under the same routing heuristic.

Replay the July 14 revision
---------------------------

.. literalinclude:: ../../../tutorial/renault_search.py
   :pyobject: stress_test

The paired sweep runs two rules against exactly the same revised releases and
requirements. The July 14 plan plays no part in the ranking. All three plans
refer to the same dates, so this is a sensitivity test within one operating
period. It cannot establish how the rule will perform next month.

.. csv-table::
   :header: "Measure", "One day", "Four days", "Change"

   Trips, 68, 49, −19
   Substitutes, 158, 131, −27
   Freight cost, 31058, 22326, −8732
   Shortage cost, 31758, 26331, −5427
   Excess stock cost, 15190, 43400, +28210
   Total cost, 78006, 92057, +14051

The four-day rule saves 19 trips and 27 substitutes. Those savings are worth
14,159. But supplier stock exceeds the allowance for 20 container-nights
instead of seven. At 2,170 each, the additional 13 container-nights cost
28,210. **Total cost increases by 14,051.**

Trace the difference to the sites
----------------------------------

Two suppliers account for the entire increase in excess charges. Supplier
28610400 incurs nine additional container-nights and 23989200 incurs four.
The remaining 33 suppliers see no change in this charge. Check the effect
by subtracting the nightly allowance from each closing balance before
summing across dates.

.. code-block:: python

   import numpy as np
   from tutorial.renault import DATA, LIMIT, ledger

   def excess_nights(days):
       _, closing = ledger(2, days)
       return np.maximum(0, closing - LIMIT[1:].T).sum(axis=0)

   extra = excess_nights(4) - excess_nights(1)
   print([(site, int(n)) for site, n in zip(DATA["suppliers"], extra) if n])

For these fixed dispatch histories, a charge of 14,159 ÷ 13, roughly
1,089 per container-night, would erase the cost difference. Ask the two
sites what happens to overflow and what it costs before committing to a
longer horizon. The choice also depends on whether the depot can release
containers on time. :doc:`stress` varies that assumption.

Reproduce the comparison
-------------------------

From the repository root, run the search with the optimization extra.

.. code-block:: bash

   uv run --extra optimize python -m tutorial.renault_search

The command prints the zero-reserve rows and the July 14 comparison. To see the
highest-ranked rule that carries a reserve, inspect the full table in Python.

.. code-block:: python

   from tutorial.renault_search import tune

   ranking = tune()
   for rule, july12, july13, regret in ranking:
       if rule[1] > 0:
           print(rule, july12, july13, regret)
           break
