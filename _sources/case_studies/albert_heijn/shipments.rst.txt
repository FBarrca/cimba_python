Choose direct and shared shipments
===================================

Fix the two stores and the next appointment. For the moment you know
the volumes exactly. A 26-container vehicle can drive to store 0,
store 3, or both. Should every truck make both stops?

Section 3.2, equations (1)–(5) of the
`paper <https://pubsonline.informs.org/doi/epdf/10.1287/opre.1040.0150>`_
allows both direct and shared deliveries within a fixed cluster.
Here is the one-vehicle-type version with two stores. A round trip to
store 0 costs 169.86, a trip to store 3 costs 405.61 and the shared
tour costs 501.25 in benchmark units.

.. csv-table:: Minimum regular transport cost for three illustrative orders
   :header: "Store 0", "Store 3", "Direct to 0", "Direct to 3", "Shared", "Cost"

   14, 10, 0, 0, 1, 501.25
   18, 12, 1, 1, 0, 575.47
   28, 12, 1, 0, 1, 671.11

For Friday's 18 and 12, one truck cannot do the job. Two shared tours
would cost 1,002.50. Direct trips remove the second stop from both
vehicles. For 28 and 12, send 26 direct to store 0, then carry the
remaining two with store 3's twelve. Even though store 0 needs two
visits, two trucks still suffice.

.. literalinclude:: ../../../tutorial/albert_heijn_levels.py
   :pyobject: shipment

For every feasible count of direct trucks, fill them first up to each
store's demand. The residual volume determines the minimum shared
truck count by rounding up. This enumeration is exact with divisible
orders, identical capacities, positive trip costs and unrestricted
split deliveries.

.. code-block:: python

   from tutorial.albert_heijn_levels import shipment

   cost, direct_a, direct_b, shared = shipment(0, 3, (28, 12))
   print(round(cost, 2), direct_a, direct_b, shared)  # 671.11 1 0 1

**Change the timing.** If the orders were known before assigning any
vehicles, both direct trips could run at the regular rate. Once a shared
truck is committed, cancelling it or replacing the route may be costly.
The first weekly simulation keeps committed tours and charges a premium
for repeating them on overflow. It does not silently substitute the
cheaper flexible shipment calculation. :doc:`mixed` then allows both
truck types in the timetable and at dispatch.

Continue to :doc:`lookahead` to choose the intervals that generated
those loads.
