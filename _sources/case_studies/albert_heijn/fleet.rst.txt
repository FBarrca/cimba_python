Assign trucks and balance depot loading
========================================

A route is a trip. A truck can drive several trips if it returns before
the next one starts. Section 5 of the
`paper <https://pubsonline.informs.org/doi/epdf/10.1287/opre.1040.0150>`_
takes the planned routes into truck assignment and workload balancing.
A depot that can serve all routes over a day may still struggle to
load several vehicles at once.

Zoom in on Monday
-----------------

The one-truck scenario plan from :doc:`lookahead` has four direct
trips in its first Monday wave. Round its mean loads to whole containers. Keep the loads frozen
while testing small changes in departure times. The
:download:`shift model <../../../tutorial/albert_heijn_fleet.py>` uses
the following assumed durations, including loading and return.

.. csv-table::
   :header: "Store", "Planned containers", "Duration in 15-minute bins"

   1, 18, 8
   2, 16, 2
   3, 9, 5
   4, 13, 7

We have six possible starts, numbered 0 through 5. A truck returning
at the start of bin 5 can leave again in bin 5. Only starts must fit
the window. Charge 100 per leased truck. At most 30 containers can
be loaded in any bin. The target is ten per bin. Score imbalance by
summing the absolute differences from ten over all six bins.

.. literalinclude:: ../../../tutorial/albert_heijn_fleet.py
   :pyobject: assign

For fixed starts, reuse a free truck or lease one if all are busy.
Each new lease is necessary because all earlier trucks are in use.
Identical vehicles and no driver constraints make this rule exact.
Now enumerate the 1,296 possible start vectors and discard infeasible
ones. Choose the smallest lease bill plus a weight times imbalance.

.. code-block:: python

   from tutorial.albert_heijn_fleet import monday, solve

   for latest, weight in [(1, 0), (5, 0), (5, 1)]:
       print(solve(monday(), latest, weight))

.. csv-table:: Simulated shift plans in store order 1 through 4
   :header: "Latest start", "Weight", "Starts", "Trucks", "Imbalance"

   1, 0, "0, 1, 0, 1", 4, 76
   5, 0, "2, 0, 0, 5", 2, 56
   5, 1, "3, 1, 0, 5", 2, 38

With both starts close together, no truck can return in time for
another trip. The wider window lets one truck serve store 2 then 1
and the other serve 3 then 4. Pricing imbalance selects a better
distribution among equally cheap fleet assignments. At zero weight
the solver keeps the first tied assignment it encounters.

**Check the loading profile.** The balanced plan loads 9, 16, 0, 18,
0 and 13 containers. It still has two empty bins. Four indivisible
jobs cannot fill six bins. Try a loading limit of 20 and check which
of the three cases becomes infeasible.

This is a local feasibility exercise. :doc:`joint` applies the same
15-minute decision to every truck serving the 207 stores, using integer
programming instead of enumeration. The full application must also
consider traffic, vehicle types, driver shifts and receiving windows.
If no assignment works, return to the timetable decision. If the
assignment works but actual orders exceed plan, go to :doc:`dispatch`.
