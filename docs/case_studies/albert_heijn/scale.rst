Scale up to 207 stores
======================

The paper's computational study covers three one-week problems, each
with 207 stores. It compares the original plan A with optimized plans.
In **solution E**, the best published plan, both visit times and routes
are optimized. The store-level data are not public, so we rebuilt
plausible instances and asked whether the policies from :doc:`policies`
can beat E's published transport cost.

Rebuild and calibrate
---------------------

#. **Demand.** Generate two 207-store panels, *persistent* and *shuffled*,
   that reproduce all 54 daily means, minima and maxima in Table 1.
   Both are consistent with the paper, yet they disagree on which stores
   are busy.
#. **Network.** Place stores on a synthetic regional map. Fit two
   parameters, a distance scale and handling minutes per container, to
   solution D's kilometres and minutes for problems 1 and 2 only.
#. **Check withheld plans.** The frozen model reproduces D3 within 0.62%
   and the six E costs with a mean absolute error of 1.00%. It schedules
   about 3% more trips than E.

Optimize the decisions together
-------------------------------

The weekly plan combines the decisions from :doc:`decisions` with two more
from Section 5 of the paper. Groups of up to four stores come from each
store's nearest neighbours. Visit times and truck bookings use the
shortest-cycle method. An integer program chooses one timetable per store.
It accounts for the fleet, loading doors and the expected cost of extra
trips, measured as a 50/50 mix of the mean and CVaR\ :sub:`0.9`.
A second program schedules every truck's departure in 15-minute bins.
Planned transport may exceed the cheapest plan found by at most 0.1%.
Standby and dispatch rules are chosen on validation weeks, as before.

.. figure:: joint.svg
   :alt: The budgeted joint plan is below published E in all six cases. The unconstrained plan is below E only in persistent problem 3.

   Planned transport cost relative to published solution E.

.. csv-table:: Planned transport cost by reconstructed problem
   :header: "Panel", "Problem", "Published E", "Joint plan", "vs E"

   Persistent, 1, "200,464", "196,025", −2.21%
   Persistent, 2, "205,939", "199,221", −3.26%
   Persistent, 3, "202,440", "197,005", −2.68%
   Shuffled, 1, "200,464", "199,863", −0.30%
   Shuffled, 2, "205,939", "201,298", −2.25%
   Shuffled, 3, "202,440", "201,086", −0.67%

**The joint plan is cheaper than E in all six reconstructions**, by 1.90%
on average. The more interesting result is what happens without the
transport budget. The best plan on validation weeks then spends 1.4% more
than E on routes, but needs 14 fewer trucks. It costs 1.7% less to operate
and 2.6% less in the worst 10% of weeks. The cheapest routes do not make
the cheapest week.

Read the claim carefully
------------------------

* We widened the route search and set the 0.1% budget **after** seeing
  the margins against E. The optimizer never reads E. Even so, beating
  it in all six cases was a design target, not a result tested on new
  instances.
* The geography, demand panels, loading doors and appointment slack are
  synthetic or assumed. Shuffled problem 1 clears E by only 601 units.
* This shows a cheaper plan on calibrated reconstructions, not a cheaper
  feasible timetable for the real network.

Reproduce
---------

.. code-block:: bash

   uv run --extra optimize python -m tutorial.albert_heijn_joint --export joint.csv --manifest trips.csv

The run takes about two minutes per case and reproduces the files byte
for byte.

* :download:`Joint optimization <../../../tutorial/albert_heijn_joint.py>`,
  :download:`15-minute depot schedule <../../../tutorial/albert_heijn_depot.py>`
  and :download:`calibration <../../../tutorial/albert_heijn_calibration.py>`
* :download:`Demand reconstruction <../../../tutorial/albert_heijn_reconstruction.py>`
  and :download:`published tables <../../../tutorial/albert_heijn_paper.py>`
* :download:`All 42 comparisons <../../../tutorial/albert_heijn_joint.csv>`
  and :download:`every truck with its departure time <../../../tutorial/albert_heijn_trips.csv>`
