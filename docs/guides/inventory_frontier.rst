How much stock buys 98% service?
================================

Work through both inventory guides in
:download:`inventory.ipynb <../../tutorial/inventory.ipynb>`
(:doc:`setup <../tutorial/notebooks>`).

The shop in :doc:`inventory_benchmark` loses €9 when it cannot supply a unit.
The buyer wants to know what changes if a lost sale costs twice as much.
A customer also wants the shop to fill 98% of demand from stock. How much
would that commitment cost?

Run the :download:`price sweep <../../tutorial/inventory_frontier.py>` from
the repository root. It imports the
:download:`store and policies <../../tutorial/inventory_benchmark.py>`.
Allow a few minutes for the five experiments.

.. code-block:: console

   $ uv run --extra highs --extra plot python -m tutorial.inventory_frontier --plot frontier.svg

Omit ``--extra plot`` and ``--plot frontier.svg`` for just the tables.
The example uses ``pycimba[highs,stats]`` and the optional ``plot`` extra.

Choose the settings again at each price
---------------------------------------

Try €3, €6, €9, €18 and €36 per lost unit. A shortage of ten units now
costs between €30 and €360. An order still costs €60 and a unit left
on the shelf still costs €1 per week.

For each price, use the same 12 training years and the same two grids
as the benchmark. Select the cheapest of six min/max rules and the
cheapest of six buffers. The store passes the price to the rolling
planner and to each simulated future in lookahead. Lookahead also uses
the newly selected min/max rule after its first order.

Why run the models again? Changing the bill for a recorded order history
tells us what the **old decisions** would cost. Here the buyer can
**change the orders**. Even the rolling planner with zero buffer may
choose different orders when a lost sale gets more expensive.

For the second question, repeat the selection in each grid using only
settings that filled at least 98% of demand on average in training.
If the grid has no such setting, report that. If the same setting
wins both times, it only needs one test run.

.. literalinclude:: ../../tutorial/inventory_benchmark.py
   :pyobject: winners

.. literalinclude:: ../../tutorial/inventory_frontier.py
   :pyobject: at_price

Freeze every choice before testing. The five experiments share 64 new
years of demand and delivery delays. Seed 1001 keeps those years separate
from both the training years (seed 11) and the original benchmark test
years (seed 99). That is why the €9 estimates differ slightly between
the two examples.

Read stock and service together
-------------------------------

.. figure:: ../static/inventory_frontier.svg
   :alt: At €9, lookahead and min/max both fill about 96% of demand with
         about 38 and 45 units on hand respectively. The unbuffered planner
         stays below 84% fill even at the highest shortage price.

   The four policies before imposing a service target. Lines join
   observations in order of increasing price. Rings mark €9. The bars
   give separate 95% confidence intervals for mean stock and mean fill.

Each year contributes two numbers. Stock is the average number of units
left after each week's sales. Fill is the number of units sold that year
divided by the number requested. A year with no demand counts as fully
served. Each year has equal weight in the reported means.

Follow the green min/max line. Several prices select identical settings,
so some points coincide.

.. list-table::
   :header-rows: 1
   :widths: 20 24 16 17 23

   * - Lost unit
     - Min/max (weeks)
     - Stock
     - Fill
     - Cost/year
   * - €3
     - 2 / 4
     - 31.9
     - 91.27%
     - €3,261
   * - €6
     - 2 / 4
     - 31.9
     - 91.27%
     - €3,683
   * - €9
     - 2.5 / 4.5
     - 44.7
     - 96.18%
     - €4,118
   * - €18
     - 2.5 / 4.5
     - 44.7
     - 96.18%
     - €4,676
   * - €36
     - 3 / 5
     - 58.6
     - 98.77%
     - €5,068

Doubling the penalty from €9 to €18 leaves the selected min/max rule
unchanged. Lookahead carries about 11.5 more units and raises fill
from 95.98% to 98.18%. Compare costs **within a price** because the
same shortage now costs twice as much.

The lines show the choices made by these policies on a finite grid.
They do not establish the least stock possible for every fill rate.
Two policies with similar stock and fill may place very different
numbers of €60 orders.

Price a service requirement
---------------------------

At €9, the two tuned policies give the following results on the test years.
Each extra cost is the annual cost with the target minus the annual cost
without it, paired by year within the same policy family.

.. list-table::
   :header-rows: 1
   :widths: 25 22 22 31

   * - Policy
     - Stock
     - Mean fill
     - Extra cost/year (95% interval)
   * - Min/max
     - 44.7 → 48.9
     - 96.18% → 98.59%
     - €440 (€347 to €534)
   * - Buffered MILP
     - 40.9 → 50.3
     - 96.64% → 98.23%
     - €265 (€221 to €308)

The smaller increase for the buffered planner can be misleading. Its
starting cost is higher. With the target, min/max costs about €4,558 a
year and the buffered planner costs €4,807.

At €3 the target adds €1,161 a year for min/max. At €36 both grids
select the same settings with and without the target, so the extra
cost is exactly zero. The intervals describe uncertainty over test
years with the selected settings held fixed. They do not account for
choosing different settings on another training sample.

**What does the customer require?** The min/max rule selected for 98%
at €9 averages 98.59% fill, yet reaches 98% in only 43 of the 64 years.
The buffered plan reaches it in 39. Its 95% interval for mean fill runs
from 97.82% to 98.63%, so even the long-run mean could fall short.
If the contract requires 98% every year, a constraint on the mean
cannot establish compliance. Specify how often a miss is acceptable,
then select and test against that requirement on fresh data.

See :doc:`../tutorial/tuning` for the same economic question in a
bottling plant and :doc:`comparing` for paired confidence intervals.
