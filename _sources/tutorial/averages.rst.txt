13. See why plans based on averages fail
========================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** Why does a plan that looks perfect on paper fail in the plant?

   **You will learn to**

   * build a plan from averages, as a spreadsheet would
   * add one source of variability at a time and see what it costs

   **Builds on** :doc:`sequential_decisions` and :doc:`optimization`.

   **Try it.** :download:`plans.ipynb <../../tutorial/plans.ipynb>` · :doc:`Setup <notebooks>`

In :doc:`sequential_decisions` a warehouse lost €70 a month by following a plan. That is
annoying, but you can live with it. Now we go to a place where a plan does real damage.

A plant bottles five drinks on one line. It can only make one at a time, and
switching takes five hours of cleaning. If a drink runs out, customers buy
another brand. On paper the line is busy 83% of the time, so there is room to
spare.

In this chapter we plan production from the averages, as a spreadsheet would.
The plan costs €6,179 a week on paper. Then we run it in a plant where orders
arrive at random, the line stops now and then and demand moves from week to
week. It costs **€19,188**, three times as much.

The next chapters use this plant to make better decisions. The script is
:download:`tutorial/bottling.py <../../tutorial/bottling.py>`, and the figures
in it are made up for the example. It needs the ``optimize`` extra.

.. code-block:: console

   $ uv run python -m tutorial.bottling

The plant
---------

.. list-table::
   :header-rows: 1
   :class: input-choices

   * - Drink
     - Cola
     - Lemon
     - Orange
     - Tonic
     - Ginger
   * - Pallets a day
     - 40
     - 25
     - 15
     - 8
     - 5

The line fills 120 pallets a day and customers want 93. It works in tanks of
20 pallets, and about every 40 running hours it stops for a three-hour repair.
Three costs pull against each other:

* **Storage** costs €1 per pallet per day, so we don't want too much stock.
* **Lost sales** cost €120 per pallet, so we don't want too little.
* **Changeovers** cost €800 each and take five hours, so we want long runs.
  But while the line makes Cola, the other four drinks only run down.

That last point is why the plant is hard to plan by hand. The drinks share
the line, so a long run or a repair on one drink causes a shortage of another
a week later.

The model
---------

The model has two kinds of parts, and each does one simple thing.

* **A drink** waits for the next order. It ships what it can from stock. What it can't ship
  is lost. Then it waits for the next order.
* **The line** asks: *which drink now?* It cleans if the drink is another one, fills one tank,
  and asks again.

The line is where the drinks get in each other's way. The chapters that follow are all
about a better answer to that one question.

Here is a drink:

.. literalinclude:: ../../tutorial/bottling.py
   :pyobject: Drink

``gap`` and ``trend`` are relative to the mean: a trend of 1.2 means demand is
20% above normal this week. If an order is larger than the stock, the plant
ships what it has and loses the rest. ``ordered`` and ``outlook`` are for the
forecasts in :doc:`forecast_policy`.

The plant has one process, the line. Before every tank it asks its ``policy``
which drink to make. An answer of -1 leaves the line idle for an hour.

.. literalinclude:: ../../tutorial/bottling.py
   :pyobject: Plant.bottle
   :dedent: 4

The plan
--------

The plant works through the drinks in a fixed order, which is how many
production schedules are written. Two numbers complete the plan. A run starts
when the next drink has fewer than ``start`` days of stock left, and ends when
it reaches ``target`` days.

.. literalinclude:: ../../tutorial/bottling.py
   :pyobject: FixedSequence

To find the best two numbers on paper, we replace every random quantity with
its mean and let :doc:`cb.Optimization <../concepts/optimization>` search.
Orders of four pallets arrive like clockwork, and every repair takes exactly
three hours.

.. literalinclude:: ../../tutorial/bottling.py
   :pyobject: tune

.. code-block:: text

   Line busy bottling: 78%, with stops: 83%
   Plan tuned on averages: start at 2.5 days, stop at 8.5

``cb.decision`` marks a parameter the search may change, and ``best.apply()``
writes the answer into the policy. Each candidate is scored by the plant's
weekly ``cost``.

Add the variability back
------------------------

Now we keep the plan and return the real plant one step at a time. Every
scenario is a set of sources for the same inputs, so the model doesn't change.

.. literalinclude:: ../../tutorial/bottling.py
   :start-at: LINE_AVERAGE =
   :end-before: def bind

We simulate 2,000 quarters of each scenario, after four weeks of warmup.

.. code-block:: text

                           Stock Changeovers   Lost  Cost/week  95th pct
   Everything average        483         3.5    0.0      6,179     6,179
   + line stops vary         476         3.5    5.5      6,791     7,374
   + orders vary             433         3.1   52.1     11,721    16,143
   + demand shifts           397         2.6  119.7     19,188    29,238

.. figure:: ../static/cost_ladder.svg
   :alt: The same plan costs 6,179 euros a week when everything is average, 6,791 with
         varying line stops, 11,721 with varying orders and 19,188 with shifting
         demand.
   :width: 100%
   :figclass: forecast-plot

   The plan never changes. Only the world around it does.

``Lost`` counts pallets per week. The plan expected none and loses 120, about
18% of demand. In the worst 5% of quarters the cost passes €29,000 a week.

Mean demand, line speed and repair time are the same in all four rows. What
changes is *when* things happen. Good and bad weeks don't cancel out: a quiet
week leaves a few more pallets in storage at €1 a day, and a busy week loses
sales at €120 each.

A small example shows how strong this effect is. A drink sells 100 pallets a week on
average, and we have 110. We count what is left over, stored for a week, and what is
lost:

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22
   :class: input-choices

   * - Demand
     - Left over
     - Lost
     - Cost
   * - 100 (average week)
     - 10
     - 0
     - €70
   * - 70 (quiet week)
     - 40
     - 0
     - €280
   * - 130 (busy week)
     - 0
     - 20
     - €2,400

Quiet and busy weeks together still average 100 pallets. But they cost €1,340 a week
on average, not €70. **The cost at average demand isn't the average cost.**

.. figure:: ../static/bottling_stock.svg
   :alt: In the plan Lemon stock moves between about 30 and 220 pallets and
         never runs out. In the simulated quarter it is empty for a fifth of
         the time.
   :width: 100%
   :figclass: forecast-plot

   Lemon stock under the same plan. The lower panel shows the quarter with
   the median cost. Lemon is out of stock for a fifth of the time.

When do you need a simulation?
------------------------------

If averages gave the right answer, a spreadsheet would do. They fail here
because the plant has three features that many supply chains share:

* **Shared capacity.** Work on one product delays the others.
* **Uneven costs.** Having too little is far worse than having too much.
* **Memory.** Today's shortage depends on what the line did last week.

.. admonition:: The idea to keep
   :class: idea-to-keep

   A plan can be perfect for the average week and fail in the real ones, because
   good and bad weeks don't cancel out.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Changeover
     - Stopping the line to clean it for another drink. It costs time and
       money.
   * - Days of stock
     - How long the stock lasts at normal demand. 100 pallets of a drink that
       sells 25 a day are four days. Also called *cover*.
   * - Variability
     - Things differ from day to day around their average: orders, repairs,
       demand.
   * - Scenario
     - The same plant with another choice of what varies.
   * - 95th percentile
     - The value that 95% of the quarters stay below. It shows what a bad
       quarter looks like.

What you learned
----------------

* A plan can be optimal on averages and still fail in the real system.
* Bind means and random sources to the same inputs to see which variability
  causes the damage.
* Compare the planned cost with the simulated cost before trusting a plan.

Where next
----------

The plan was tuned for a plant that doesn't exist. We could tune it again on
the real one, but it would still follow the same fixed order whatever happens.
:doc:`framing` looks at the choice behind the plan: what should the line make
next, given what we know now?
