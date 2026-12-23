5. Measure savings, service and regret
======================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** How much can the buyer save, and what service does that buy?

   **You will learn to**

   * check the replay against the hidden requests
   * measure regret against the cheapest feasible schedule for each year
   * compare policies using paired cost differences

   **Builds on** :doc:`replay`.

The script is :download:`tutorial/retail_decision.py <../../../tutorial/retail_decision.py>`.
Run it from the repository root.

.. code-block:: console

   $ uv run --extra highs --extra optimize --extra stats python -m tutorial.retail_decision

Open the answer key
-------------------

The synthetic shop has a mean demand of 20 units a week. Its
generator kept a second record of all requests. We used only the
visible history to fit demand and tune the rules. Now we can check
a number that a real retailer seldom gets to see.

First check that the records match the synthetic example. Then
replace the generated requests with a trace of what customers actually
asked for. Keep the buyer, prices and shipping calendar unchanged.

.. literalinclude:: ../../../tutorial/retail_decision.py
   :pyobject: check_year

.. code-block:: text

   Week 108 requests: 53
   (30, 60): sold 46, annual cost €3,906, saving €0
   (50, 100): sold 36, annual cost €3,632, saving €274
   (45, 95): sold 36, annual cost €3,732, saving €174

The grid rule saved €274 against a replay estimate of €243. The
optimized rule saved €174 against an estimate of €152. The grid wins
this year. Will the same rule win on average?

Check a run of bad luck
-----------------------

In week 108 customers actually wanted 53 units. The old rule had 46.
The grid rule had only 36. It had ordered more in week 105 and so
skipped week 107's order. It lost ten more sales in week 108.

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

.. literalinclude:: ../../../tutorial/retail_decision.py
   :pyobject: audit_years

The benchmark's ``hindsight`` function uses dynamic programming. It
tries each feasible case count from every stock and pending state,
working backward from week 52. The buyer in this calculation knows
every future request and delay. The simulated buyers still order
before seeing either input.

Subtract the vector of 64 yearly minima from each row of annual
costs. A negative result would mean that one buyer beat a planner
who knew the future. Check the calendar and the charges if that happens.

.. literalinclude:: ../../../tutorial/retail_decision.py
   :pyobject: annual_regret

.. literalinclude:: ../../../tutorial/retail_decision.py
   :pyobject: report_years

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

Return to the four rows of costs. For each pair, ``compare`` takes
row ``b`` minus row ``a`` within each year. ``reveal`` calls it for
the three comparisons we care about.

.. literalinclude:: ../../../tutorial/retail_decision.py
   :pyobject: compare_costs

.. literalinclude:: ../../../tutorial/retail_decision.py
   :pyobject: reveal

.. code-block:: text

   Current minus grid: €449, 95% CI €346 to €552
   Grid minus search: €77, 95% CI €20 to €134
   Service minus grid: €671, 95% CI €602 to €741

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

Change the default ``threshold`` in ``report_years`` from ``.98`` to
``.95`` and run the script again. How often does the grid rule meet
that target? It averages 95.00% fill but reaches 95% in only 35 of 64 years.

The cost-only experiment favors 45 / 95 on these fresh years. A buyer
who needs 98% mean fill would choose 70 / 120 among these four. Before
a real pilot, check the shortage price and start logging requests the
shop couldn't fill. Part 4 showed why both matter.

.. admonition:: The idea to keep
   :class: idea-to-keep

   Regret measures the gap to a buyer who knows the future.
   A paired comparison estimates the saving from a rule you can use.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Hindsight cost
     - The lowest feasible cost with all requests and delivery delays known.
   * - Regret
     - A rule’s cost minus the hindsight cost for the same year.

What you learned
----------------

* Recover the exact calendar with ``.prefix()`` and solve it once per year.
* Subtract each year's lower bound from all four rows of costs.
* Compare annual fill with the fraction of years that meet a service target.

Where next
----------

* :doc:`../../guides/inventory_benchmark` replaces stable demand with
  seasonality and compares the rule with rolling plans and lookahead.
  The guide works through the dynamic program used for hindsight.
* :doc:`../../guides/inventory_frontier` retunes at five shortage prices
  and plots stock against fill. Use it when finance disputes the €9.
* :doc:`../proving` develops the pilot design and monitoring plan.
