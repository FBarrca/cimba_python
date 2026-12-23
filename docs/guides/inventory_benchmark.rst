Compare four inventory policies in one store
============================================

A shop reviews one product every Monday. The supplier sometimes takes an
extra week. Is a weekly optimization worth the extra work if you already
have a good min/max rule?

Run the :download:`complete example <../../tutorial/inventory_benchmark.py>`
from the repository root. The example uses PyCimba's ``highs`` and ``stats``
extras. The development environment already includes SciPy.

.. code-block:: console

   $ uv run --extra highs python -m tutorial.inventory_benchmark

The script tunes two policies on 12 simulated years, then compares all four
on 64 new years. It solves 10,400 small mixed-integer linear programs
(MILPs), so allow a few minutes on a laptop.

Start with the same store
-------------------------

The store starts with 60 units and no open orders. Each week goes like this:

1. Receive deliveries. The policy sees the week, the units on the shelf and
   the units already due next Monday. It can order zero to eight cases of
   ten units each. Placing an order costs €60, whatever its size.
2. Customers arrive. The public forecast repeats every 13 weeks. Multiply
   it by one plus a normal error with standard deviation 0.3, round to the
   nearest unit and set negative demand to zero. A unit that the shop
   cannot sell costs €9 and the customer leaves.
3. Pay €1 per unit left on the shelf. An order arrives next Monday with
   probability 70% and one Monday later otherwise. The supplier confirms
   the delay in time for the next review.

For example, suppose the shop sells all 60 units and the four cases it
ordered are delayed. It starts the next week with **zero on the shelf and
40 due**. If it orders six more cases and they arrive on time, both shipments
arrive together. It will have 100 units for the following week. Nothing in
either shipment can fill this week's lost sales.

.. literalinclude:: ../../tutorial/inventory_benchmark.py
   :pyobject: advance

Every policy uses the same accounting for 52 weeks. We model a shop that
will keep trading, so policies keep ordering through the last week.
There is no liquidation or credit for open orders at the cutoff.

.. literalinclude:: ../../tutorial/inventory_benchmark.py
   :pyobject: Store

Notice where the two input reads happen. Each week the shop decides first,
then draws demand and a delivery delay, **even if it ordered nothing**.
That keeps a supplier delay in week 8 tied to week 8 for every policy.
Drawing only on order weeks would give the same delay to each policy's
eighth order, which could fall in quite different weeks.

Change only how the shop orders
-------------------------------

**Min/max.** Add what is due to what is on hand. If the total falls below
the minimum, top it up to the maximum, rounding up to cases and respecting
the order limit. Both thresholds are multiples of this week's forecast.
This is a policy function approximation (PFA).

.. literalinclude:: ../../tutorial/inventory_benchmark.py
   :pyobject: min_max

**Rolling MILP.** Estimate what will remain after this week's forecast
sales and add the receipts already due. Plan orders for the next three
delivery weeks, assuming each new order takes one week. Each week of the
plan has an integer number of cases and a binary variable for the fixed
order cost. Carry leftover stock forward and write off lost sales.
Place only the first order. Next Monday, solve again with the actual stock.

**Buffered MILP.** Use the same planner, adding a buffer once to the first
delivery week's requirement. For example, with 20 units available and a
forecast of 30, the net requirement is 10 units. A buffer of 30 changes it
to 40. Only the planner sees this adjustment. The store still charges for
what actually happens. This combines direct lookahead with a cost function
approximation (CFA).

.. literalinclude:: ../../tutorial/inventory_benchmark.py
   :pyobject: Rolling

**Stochastic lookahead.** Try all nine possible orders. For each of 32
imagined six-week futures, try every first order against the same demand
and delays, then let the tuned min/max rule handle later weeks. Choose the
first order with the lowest average cost. Next week, do the whole exercise
again. This is a rollout, a form of direct lookahead (DLA).

.. literalinclude:: ../../tutorial/inventory_benchmark.py
   :pyobject: rollout

.. literalinclude:: ../../tutorial/inventory_benchmark.py
   :pyobject: Lookahead

The rollout knows the distributions used to generate demand and delays.
It draws its own futures from ``cb.random``, independently of the store's
two inputs. Increasing the number of futures changes its estimate of each
order's cost without changing what happens in the shop.

Tune first, then compare
------------------------

Try six pairs of min/max thresholds and six buffer sizes, including zero.
Choose the lowest mean cost in each group. The buffer search can select
zero, in which case the two MILPs will make identical decisions.

.. literalinclude:: ../../tutorial/inventory_benchmark.py
   :pyobject: tune

Freeze these settings and change the seed for the final experiment. Each
column of ``trials.cost.values`` now holds the four costs for one test year.

.. literalinclude:: ../../tutorial/inventory_benchmark.py
   :pyobject: benchmark

.. code-block:: text

   Min/max: 2.5/4.5 weeks, buffer: 30 units
   Policy          Cost/year   Stock   Fill   Orders   Change vs min/max (95% CI)
   Min/max            4091.7    44.4  96.3%    20.7        -
   Rolling MILP       5177.9    16.5  82.3%    28.9  +1086.2 (+953.1 to +1219.3)
   Buffered MILP      4522.0    40.2  96.5%    31.9   +430.3 (+362.4 to +498.2)
   Lookahead          4093.4    37.3  95.3%    24.3     +1.7 (-80.5 to +83.9)

Stock is the mean number of units left at the end of a week. Fill is the
average of each year's fraction of demand served. The Orders column counts
weeks with a purchase. The last column subtracts min/max cost from each policy's
cost **within the same year**, then reports the mean and its paired 95%
confidence interval.

The plain planner carries little stock and misses almost 18% of demand.
The buffer brings service back up, but the buffered planner places about
11 extra orders a year. Those orders alone cost about €670.

**Would you replace min/max?** On cost alone, we would keep it. Lookahead
holds about seven fewer units, but it orders more often and loses more
sales. Its interval includes both a saving and an increase in cost. This
experiment cannot tell which is cheaper. It also says nothing about a
store with different delay probabilities or costs.

To try a different question, change ``ORDER`` in the script and rerun both
stages in a fresh process. Which policy benefits most when ordering is cheap?
If you use these results to design a new policy, reserve another seed for
its final comparison.

See also :doc:`policies`, :doc:`../concepts/solvers`,
:doc:`../tutorial/lookahead` and :doc:`comparing`.
