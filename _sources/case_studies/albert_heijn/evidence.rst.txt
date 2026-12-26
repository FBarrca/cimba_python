Separate the weekly plan from daily dispatch
=============================================

Gaur and Fisher describe two clocks. Every few months planners revised
a weekly timetable. Each day dispatchers dealt with actual orders. A
store could rely on its regular delivery time even when that day's
volume required an extra vehicle.

Read sections 3, 5 and 6 of the
`original paper <https://pubsonline.informs.org/doi/pdf/10.1287/opre.1040.0150>`_.
The inventory routing module chooses delivery times and routes. Truck
assignment deals with vehicle availability and working time. Workload
balancing adjusts departures to fit loading capacity at the distribution
centre. The authors describe a phased introduction, beginning with
existing delivery times and later allowing the system to change them.

We study the first module and the cost of exceptions. The simulated
depot has enough vehicles and loading capacity for simultaneous
departures. A route has a distance cost but takes no time on the
simulation clock. Its slot represents a common replenishment time for
the stores. A real dispatcher would still need to check travel times,
receiving windows, driver hours and loading peaks.

What can we reproduce?
-----------------------

Start with Tables 1 and 2 on page 819. Each problem covers one week at
one distribution centre serving 207 stores. The capacity is 26 roll
containers. Even the busiest store on Saturday in problem 1, with 68
containers, would need at least three truckloads of capacity to cover
that volume. It need not receive all three on Saturday.

Run the :download:`paper calculations <../../../tutorial/albert_heijn_paper.py>`
with ``python -m tutorial.albert_heijn_paper``. Solution A is the original
plan. C keeps the delivery times and optimizes routing. E also optimizes
the timing. C and E allow more than two stops.

.. csv-table:: Published routes and recalculated comparisons
   :header: "Problem", "Volume bound", "E routes", "E vs A saving", "E vs C saving"

   1, 610, 704, 17.42%, 6.94%
   2, 623, 727, 16.79%, 6.56%
   3, 614, 708, 16.74%, 6.75%

For the bound, subtract 0.005 from each printed daily mean to allow
for rounding. Sum the six values, multiply by 207, divide by 26 and
round up. This is the minimum number of loads implied by volume alone
in a repeating week. The gap to E includes geography and scheduling
constraints. It does not measure avoidable trips.

Compute each reduction as one minus E cost divided by the comparator
cost, then average the three percentages. E saves 16.98% against A.
The paper reports a further 6.0% gain moving from C to E. Expressing
the difference between C and E as a share of A gives 6.01 percentage
points on average. Using C itself as the denominator gives a 6.75%
reduction. The same distinction explains the reported 5.6 points
between B and D, the two alternatives limited to pairs.

How much driving time can we trade for distance?
------------------------------------------------

Suppose a route planner can save 100 kilometres by adding two hours
to the week. Would the historical cost measure reward that change?
Table 2 reports weekly distance, time including handling, and cost for
each solution. Fit a two-rate model to the twelve A–D rows and check
the arithmetic on the three E rows. This is a retrospective check
on reported plans, not a forecast of another week.

.. code-block:: python

   from tutorial.albert_heijn_paper import COST, KM, MINUTES, fit_rates, historical_cost

   rates = fit_rates(COST)
   estimate = historical_cost(KM[:, 4], MINUTES[:, 4], rates)
   print(rates.round(6))  # [0.600001, 50.000004]
   print((estimate - COST[:, 4]).round(2))  # [0.04, 0.04, 0.09]

The fitted rates are about **0.60 per kilometre and 50 per hour**.
These are inferred cost units. They do not establish the terms of
any truck lease. A reduction of 100 kilometres saves 60 units, enough
to pay for 72 additional minutes. Adding two hours would raise cost
by about 40 units.

.. csv-table:: Published E cost and reconstruction from E distance and time
   :header: "Problem", "Published", "Fitted", "Time share of estimated A to E saving"

   1, 200463.7, 200463.74, 64.8%
   2, 205939.2, 205939.24, 65.1%
   3, 202440.1, 202440.19, 65.3%

For problem 1, E cuts 32,869 minutes and 24,828.1 kilometres relative
to A. Multiply each change by its own rate before comparing them.
Time accounts for nearly two thirds of the estimated reduction across
the three problems. That is why a cheaper distance-only teaching plan
does not by itself establish a historical improvement.

What would establish an improvement?
-------------------------------------

A replacement for E must serve the same orders on the same network
and respect the same constraints. Reconcile the route manifest to
store-hour demand, including the last visit across the week boundary.
Check truck access, capacities, travel times and receiving windows.
Only then compare the weekly bill with the appropriate E row. The
cost reconstruction checks totals but cannot certify these conditions.

Section 5 lists store information, hourly forecasts, truck parameters,
travel matrices, traffic delays, receiving windows and vehicle access
rules. The published summaries cannot determine these inputs. The
`author’s research page <https://gaurresearch.wordpress.com/>`_,
`Wharton listing <https://fishmandavidson.wharton.upenn.edu/published-papers/>`_
and `DOI dataset search <https://api.datacite.org/dois?query=10.1287%2Fopre.1040.0150>`_
did not yield the three sets of input files.

A public network for the exercise
---------------------------------

For a runnable network we use the small inventory routing benchmark
from Archetti et al. hosted by
`Leandro Coelho <https://www.leandro-coelho.com/instances/inventory-routing/>`_.
In the `archive <https://www.leandro-coelho.com/wp-content/uploads/2012/06/instances_irp.zip>`_,
open ``Instances_lowcost_H6.zip`` and find ``abs1n5.dat``.

.. csv-table:: Inputs retained from the benchmark
   :header: "Model index", "File node", "x", "y", "Daily demand"

   Depot, 1, 154, 417, "—"
   0, 2, 172, 334, 65
   1, 3, 267, 87, 91
   2, 4, 148, 433, 75
   3, 5, 355, 444, 43
   4, 6, 38, 152, 64

The coordinates provide geometry only. We measure straight-line distance
in benchmark units. Divide each benchmark demand by the five-store
mean and multiply by the corresponding daily mean in Table 1. This
preserves the published daily mean in expectation, while the benchmark
sets relative store sizes. We replace the benchmark's inventory bounds,
vehicle capacity, holding costs and horizon. Neither the coordinates
nor the resulting orders describe Albert Heijn stores.

Decisions and constraints
-------------------------

* Divide Monday through Saturday into morning and afternoon slots of
  six trading hours each. Slot 0 is Monday morning, slot 9 is Friday
  afternoon and slot 11 is Saturday afternoon. After slot 11 comes
  next Monday's slot 0. Closed hours consume no demand.
* Assign each store to one permanent group of one or two stores.
  Each group travels from the depot and back. The two possible orders
  for a pair have equal length under symmetric distances.
* Allow at most three slots between visits. A delivery covers all
  demand from its slot up to, but excluding, the next visit. Earlier
  visits therefore change the quantity on the preceding truck.
* Limit a planned truck to 26 containers. When an order exceeds this
  capacity, extra vehicles carry the excess immediately.

These are teaching choices. The two-store limit mirrors one stage
of the paper's implementation. Our three-slot limit counts trading
time and would require a separate freshness check over the weekend.

**Try it.** Compute the depot round trips for stores 0 and 3. Separately
they cost 169.9 and 405.6 distance units. Together the tour costs 501.3.
Before claiming that saving, identify when the dispatcher learns
the actual load and who pays for an extra trip. Explore :doc:`reconstruction` before fitting the forecast.
