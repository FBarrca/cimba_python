Build policies for planning and dispatch
=========================================

A useful benchmark gives the optimizer only half the decision. Fix all
visits at the start of each trading day, then find the cheapest feasible
grouping. This **fixed-time policy** measures what routing alone can do.
Now give the planner control over the visit times too.

Look ahead through the weekly boundary
---------------------------------------

For each group, draw an arc from slot t to slot t + d if the truck can
cover the next d slots and d is at most three. Charge one round trip
for that arc. A path from a slot to the same slot one week later
describes a repeating timetable. A cheap last trip that leaves a gap
before next week's first delivery is infeasible.

Gaur and Fisher's Figure 3 gives a seven-period example. The path
1 → 3 → 6 → 8 delivers at 1, 3 and 6. The last delivery covers periods
6 and 0. Another path, 0 → 2 → 4 → 7, also covers exactly seven periods.
The first test in the :download:`test suite <../../../tests/tutorial/test_albert_heijn.py>`
uses the six illustrated arcs and checks both paths with unit trip costs.

.. literalinclude:: ../../../tutorial/albert_heijn.py
   :pyobject: cycle

For each possible first slot, store the cheapest path to each later
endpoint. Extend it only from the preceding three slots. Trying starts
0, 1 and 2 suffices because the visit gap cannot exceed three. In the
twelve-slot exercise, a trip starting at 10 with duration three covers
10, 11 and 0. Modulo indexing handles this boundary in both planning
and replay.

Choose the groups
-----------------

There are 26 partitions of five stores into singles and pairs. Find
the cheapest cycle for each candidate group, then sum those costs
within each partition. Choose the cheapest feasible partition. This
works because groups do not compete for loading bays or trucks in our
model. It is an exact search for the restricted **planned** cost.

.. literalinclude:: ../../../tutorial/albert_heijn.py
   :pyobject: plan

The **joint policy** uses mean loads. The **buffered policy** modifies
the capacity constraint by reserving ``z`` standard deviations. This
is a parametric cost function approximation (CFA). It changes the
optimizer's feasible set to account for a cost omitted from the planned
distance objective. Simulation selects the parameter.

.. code-block:: python

   from tutorial.albert_heijn import forecasts, plan, weeks

   stats = forecasts(weeks(10, 52))
   for z in (0, 0.5):
       routes = plan(stats, z)
       print([r for r in routes if 2 in r[2]])

At zero, store 2 receives four visits starting at 1, 4, 7 and 10.
At half a standard deviation it receives five at 0, 2, 5, 8 and 10.
The fixed-time plan pairs stores 0 and 3. Both flexible schedules
serve them separately.

Price the extra trips directly
------------------------------

The buffer treats two intervals with similar means and deviations alike.
A spill on a distant route costs more than a spill near the depot.
A **scenario policy** puts that cost into the shortest path calculation.
For each candidate arc, count how many extra trucks each training order
would require. Multiply the mean count by 1.5 times the tour length and
add the regular trip cost. Keep the same mean-load feasibility check as
the joint policy.

.. code-block:: python

   training = weeks(10, 52)
   scenario = plan(forecasts(training), 0, scenarios=training)

This minimizes mean training cost over the allowed partitions and
cycles when every extra trip is hired. Linearity of expectation lets
us sum arc costs even when loads are correlated. The calculation
would no longer be exact with one shared standby allowance, because
using it on one route affects another. Test that decision separately.

Next, :doc:`mixed` relaxes the one-truck limit and tests the value of
choosing the shipment mix at every visit.
