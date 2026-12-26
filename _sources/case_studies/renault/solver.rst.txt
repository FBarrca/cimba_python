4. Can the same deliveries use cheaper routes?
==============================================

Keep every supplier's quantity and delivery date fixed. A dispatcher
can still change which stops share a truck and which supplier the driver
visits first. How much does the nearest-neighbour rule leave on the table?

Build a route catalogue
-----------------------

With 35 sites and at most three stops, there are 7,175 nonempty sets
of destinations to consider. For a triple, try all six orders. Drop
those that require more than ten driving hours and retain the cheapest
remaining order per set. This leaves **6,023 feasible routes**.

Normally the load would affect feasibility. Here the largest three
supplier allowances across all dates are 92, 33 and 30. Even their sum
of 155 fits inside a 260-unit vehicle. The loading rule never sends more
than today's allowance. We can therefore build one catalogue before
simulation. The guard in the code checks this condition.

.. literalinclude:: ../../../tutorial/renault_solver.py
   :pyobject: catalogue

Cover every requested stop exactly once
---------------------------------------

Give each route a binary variable. For each supplier, sum the variables
for routes visiting that site. Require the sum to equal one if a delivery
is due today and zero otherwise. Minimize the freight charge across
selected routes. This is a set partitioning problem.

.. literalinclude:: ../../../tutorial/renault_solver.py
   :pyobject: problem

Pyomo declares the constraints once. Each morning the PyCimba worker
updates the right-hand sides from the manifest, solves with HiGHS and
records the selected routes. The inherited inventory process still ships
the same quantities. The solver optimizes freight for the given manifest.
It cannot change the supplier's stock trajectory.

.. literalinclude:: ../../../tutorial/renault_solver.py
   :pyobject: Consolidated

.. code-block:: bash

   uv run --extra highs python -m tutorial.renault_solver

.. csv-table:: July 14 replay with the July 12 forecast and no reserve
   :header: Days, Greedy trips, HiGHS trips, Greedy freight, HiGHS freight, Saving

   1, 68, 66, 31058, 28556, 2502
   3, 50, 47, 22262, 20437, 1825
   5, 46, 45, 21564, 20041, 1523

Inspect the first day's three-day cover routes. The route catalogue stores
site indices in driving order. The depot precedes every route.

.. code-block:: python

   from tutorial.renault import DATA
   from tutorial.renault_solver import ROUTES, solve

   result = solve()
   days = result.departure.trial(1, 0)[1]
   selected = result.selected.trial(1, 0)[1]
   for route in selected[days == 0]:
       cost, order = ROUTES[int(route)]
       print(cost, [DATA["suppliers"][s - 1] for s in order])

Under three-day cover the 1,825 freight saving reduces total cost to
73,251. Under five-day cover even the best routes leave a cost of
111,271. Routing alone cannot recover the charge for excess stock at
supplier 28610400.

Next, :doc:`lookahead` changes the manifest itself. It uses the original
greedy routing rule for every candidate so the comparison isolates the
loading decision.
