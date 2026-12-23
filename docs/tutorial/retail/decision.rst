5. Measure savings, service and regret
======================================

.. admonition:: Your task
   :class: chapter-goals

   Use the synthetic answer key to check the replay. On fresh
   PyCimba trials, compute paired cost differences and measure
   regret against a schedule with perfect foresight.

Open the answer key
-------------------

.. code-block:: console

   $ uv run --extra highs --extra optimize --extra stats python -m tutorial.retail_replay --reveal

The ledger was generated with weekly demand averaging 20 units. Its
generator kept a second record of all requests. The fitting and tuning
functions only received the visible history or its fitted mean. Now we
can check a number that a real retailer seldom gets to see.

In this exercise the current buyer incurred €3,906 in holding, ordering
and lost sales costs.
The grid rule spent €3,632 with the same requests and transit times.
It saved €274 against a replay estimate of €243. The optimized rule
saved €174 against an estimate of €152. The grid wins this one year.
Will the same rule win on average?

Check a run of bad luck
-----------------------

In week 108 customers actually wanted 53 units. The old rule had 46.
The grid rule had only 36. It had ordered more in week 105 and so
skipped week 107's order. It lost ten more sales in week 108.

**Try it.** Verify that week before looking at the totals.

.. code-block:: python

   import cimba as cb
   from tutorial.retail_history import OLD, TRAIN, history, synthetic
   from tutorial.retail_replay import replay, saving

   _, test = history()
   _, wanted = synthetic()
   orders = replay(test, [OLD, (50, 100)], cb.inputs.trace(wanted[TRAIN:]), capture=True)
   print(wanted[TRAIN + 3])
   print([orders.sales.trial(i, 0)[1][3] for i in (0, 1)])
   print(orders.cost.values[:, 0], saving(orders)[0])

The old and new rules lost seven and seventeen units respectively that
week. A cheaper year can include worse weeks. Before a pilot, identify
which shortages have consequences the €9 charge fails to capture.

Try 64 new years
----------------

Use a fresh seed and the synthetic generator's mean of 20. Begin each
independent year with 60 units and no open orders. All four rules see
the same requests and delays within a year.

Use ``.prefix()`` to retrieve the exact demand and delivery calendar
consumed by the first rule in each year. Since the sweep shares inputs,
one hindsight solve per year suffices for all four rules.

.. literalinclude:: ../../../tutorial/retail_replay.py
   :pyobject: audit_years

The benchmark's ``hindsight`` function uses dynamic programming. It
tries each feasible case count from every stock and pending state,
working backward from week 52. The buyer in this calculation knows
every future request and delay. The simulated buyers still order
before seeing either input.

.. code-block:: python

   import cimba as cb
   import numpy as np
   from tutorial.retail_history import OLD
   from tutorial.retail_replay import audit_years

   rules = [OLD, (50, 100), (45, 95), (70, 120)]
   fresh, bounds = audit_years(rules)
   regret = cb.Samples(fresh.cost.values - bounds)
   assert np.all(regret.values >= 0)
   print("Hindsight", round(bounds.mean()))
   for i, rule in enumerate(rules):
       fill = fresh.fill.values[i]
       print(rule, round(fresh.cost.mean()[i]), f"{fill.mean():.2%}",
             sum(fill >= .98), round(regret.mean()[i]))
   for a, b in [(1, 0), (2, 1), (1, 3)]:
       paired = fresh.cost.compare(a=a, b=b)
       print(rules[b], "minus", rules[a], round(paired.difference),
             np.round(paired.confidence_interval()))

.. list-table::
   :header-rows: 1
   :widths: 23 17 18 21 21

   * - Rule
     - Cost/year
     - Mean fill
     - Years at 98%
     - Regret/year
   * - Old 30 / 60
     - €3,813
     - 79.51%
     - 0 of 64
     - €1,765
   * - Grid 50 / 100
     - €3,364
     - 95.00%
     - 12 of 64
     - €1,316
   * - Search 45 / 95
     - €3,287
     - 93.75%
     - 7 of 64
     - €1,239
   * - Service 70 / 120
     - €4,035
     - 98.67%
     - 47 of 64
     - €1,987

Read the paired comparisons
---------------------------

* **Current minus grid.** The grid saves €449 per year, with a paired
  95% confidence interval of €346 to €552. This measures simulation
  uncertainty about a mean under one demand model. Part 4 measured
  how missing requests affect a single year's result.
* **Grid minus search.** The optimizer saves another €77 (€20 to €134)
  on average. Mean fill drops from 95.00% to 93.75%. An objective
  that only prices shortages at €9 accepts that trade.
* **Service minus grid.** Requiring 98% mean fill in the grid search
  costs €671 (€602 to €741) relative to the grid winner. The service
  rule still misses 98% in 17 of 64 individual years.

**Why is regret so much larger?** The hindsight schedule averages
€2,048. Even the cheapest tested rule trails it by €1,239. Perfect
foresight lets the planner anticipate slow deliveries and skip orders
that would arrive after year end. That gap is a bound on what better
decisions could save under the same constraints.

Try a different service requirement
-----------------------------------

Add ``print((fresh.fill.values >= .95).mean(axis=1))`` to the example.
It gives the fraction of years that each rule fills at least 95% of
requests. Compare this with ``fresh.fill.mean()``. A buyer who needs
95% fill in most years is asking a different question from a buyer who
needs 95% on average.

The cost-only experiment favors 45 / 95 on these fresh years. A buyer
who needs 98% mean fill would choose 70 / 120 among these four. Before
a real pilot, check the shortage price and start logging requests the
shop couldn't fill. Part 4 showed why both matter.

Further experiments
-------------------

* :doc:`../../guides/inventory_benchmark` replaces stable demand with
  seasonality and compares the rule with rolling plans and lookahead.
  The guide works through the dynamic program used for hindsight.
* :doc:`../../guides/inventory_frontier` retunes at five shortage prices
  and plots stock against fill. Use it when finance disputes the €9.
* :doc:`../proving` develops the pilot design and monitoring plan.
