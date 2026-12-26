Plan the shipment mix across the whole week
============================================

Suppose the two stores share a truck on Monday. Must they also share
on Friday? In section 3 of the
`paper <https://pubsonline.informs.org/doi/epdf/10.1287/opre.1040.0150>`_
the group stays together throughout the week, but its shipments can
change. The planner can book several trucks for the same appointment.

This experiment brings :doc:`shipments` and :doc:`lookahead` together.
Both policies can use every group size, split orders and choose visits
up to three slots apart. Both must book enough regular capacity for
the mean forecast. Both use the same dispatch optimizer when orders
arrive. Only the cost used to choose the plan changes.

Book trucks before orders arrive
---------------------------------

For each possible group and interval, estimate each store's mean load.
Enumerate direct trips to each store. After filling those trucks, divide
the remaining volume by 26 and round up to get the minimum number of
shared tours. A shared vehicle visits the whole group. Try every stop
order to find the shortest tour.

* **Mean plan.** Minimize the cost of the regular trucks. For a given
  number of direct trips, choose the minimum feasible shared count.
* **Scenario plan.** Also consider booking more shared capacity. For
  each candidate, add the average cost of hiring extra trucks across
  the 52 training weeks. A booking covering every observed store
  maximum needs no further capacity, which bounds the search.

The two policies use identical forecast information. They differ in
how they value protection against orders above the mean. See
:download:`the complete experiment <../../../tutorial/albert_heijn_mixed.py>`.

.. code-block:: python

   from tutorial.albert_heijn_mixed import optimize, weeks

   train = weeks(10, 52)
   score, visits = optimize(train)
   for visit in visits:
       if visit.stores == (0, 3):
           print(visit.start, visit.duration, visit.trucks)

.. csv-table:: Mean plan for stores 0 and 3
   :header: "Start", "Slots covered", "Direct to 0", "Direct to 3", "Shared"

   Monday morning, 3, 0, 0, 1
   Tuesday afternoon, 3, 0, 0, 1
   Thursday morning, 3, 1, 1, 0
   Friday afternoon, 3, 1, 1, 0

One fixed pair thus switches from a single shared tour to two direct
trips. The last visit covers the whole of Saturday. The opening
example's Saturday afternoon visit was a proposal, not a requirement.

Value a commitment at dispatch
-------------------------------

Return to Friday's example. Suppose a shared truck has already been
paid for when orders of 18 and 12 arrive. Hire a direct trip to the
nearer store for four units and put 14 and 12 on the shared truck.
The bill is approximately 501.25 + 1.5 × 169.86 = 756.04. Had both
orders been known before booking, two regular direct trucks would
have cost 575.47. The difference measures the cost of that particular
commitment under the assumed rates.

The PyCimba process consumes one order per store at each scheduled
visit. Regular trips are paid even if the orders turn out to be zero.
After accounting for direct capacity, the dispatcher optimizes how to
cover the residual with the shared capacity already paid for and any
additional direct or shared trucks. No standby contract is available
in this experiment.

.. literalinclude:: ../../../tutorial/albert_heijn_mixed.py
   :pyobject: MixedDispatch

Optimize the week and check the result
---------------------------------------

For each of 31 nonempty store groups, use the cyclic shortest path to
choose the visits. To find the cheapest partition, take the first
unassigned store and try every group containing it that fits among
the remaining stores. Add the best cost for the remaining stores and
keep the cheapest choice. Caching by remaining set avoids solving
the same subproblem repeatedly.

This enumeration is exact for the stated five-store model. It relies
on independent groups, unlimited hired vehicles and additive costs.
It would be impractical to enumerate every subset of 207 stores.

Run ``python -m tutorial.albert_heijn_mixed``. First fix all appointments
at daily opening, then let the optimizer move them. Repeat each search
with groups of at most two and then with all five stores eligible.
This echoes the paper's comparisons, with a fixed partition throughout
and no travel-time windows. On this geometry larger groups do not
reduce the mean plan's cost. Flexible times lower the planned bill
from 9,669.49 to 7,692.42. The scenario plan books 20 trips instead of
18, raising the planned bill to 8,166.68.

.. csv-table:: Simulated total weekly cost including hired trips
   :header: "Demand profile", "Fixed times", "Flexible mean", "Flexible scenario", "Scenario minus mean (95%)"

   1, 11320.44, 9569.36, 9481.55, −87.81 ± 33.04
   2, 11451.92, 9740.40, 9660.59, −79.81 ± 34.53
   3, 11381.78, 9615.10, 9563.60, −51.50 ± 33.42

These paired comparisons use 3,000 fresh weeks per profile, seeds
201–203. The plans stay fixed after training on profile 1 with seed
10. The intervals reflect simulation error conditional on those plans.
They assess a change in planning objective in the teaching model.
They cannot establish a saving on Albert Heijn's historical routes.

Does the recommendation survive a different history?
-----------------------------------------------------

Refit both plans on ten separate 52-week histories, seeds 300–309.
Replay every pair on the same 1,000 new weeks from profile 1, seed
310. The scenario plan costs less in nine comparisons. For seed 307
it costs **37.2 more** per week. A cost interval for a single fitted
plan misses this source of uncertainty. Before recommending a change,
repeat the comparison on multiple planning windows and check how often
the timetable itself changes.

Return to the one-truck schedule in :doc:`fleet` to investigate which
departures can share a vehicle over the course of a shift.
