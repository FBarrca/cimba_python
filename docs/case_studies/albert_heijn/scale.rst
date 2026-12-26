Test the policies on 207 stores
================================

This sensitivity analysis returns to the original three synthetic
layouts. It deliberately omits the distance and handling adjustments
from :doc:`calibration`. Use that chapter for the calibrated comparison.

**Does a more expensive timetable pay for itself when orders arrive?**
In all 18 reconstructed cases, the scenario plan spent more on regular
trucks than the mean-based plan and less overall. The comparison with
the historical plans depends on geography and time assumptions.

Download the :download:`72 plan results <../../../tutorial/albert_heijn_207_results.csv>`
and :download:`experiment <../../../tutorial/albert_heijn_207.py>`.
From a source checkout, use SciPy from the optimization extra.

.. code-block:: bash

   uv run --extra optimize python -m tutorial.albert_heijn_207 --export results.csv

Build a network and an order history
-------------------------------------

Use both :doc:`reconstruction` panels and all three Table 1 problems.
The daily forecast at every synthetic store is known when planning.
The uncertain part is how much that store will actually order.

* **Geography.** Draw 207 locations uniformly over a disk around a
  central depot. The compact, regional and wide disks have radii of
  45, 65 and 85 km and independent layouts. Multiply straight-line
  distances by 1.2. These are assumptions, not Dutch road measurements.
* **Time.** Allow morning appointments at every store. A fixed random
  draw gives each store an 80% chance of accepting afternoons too.
  Use 50 km/h in the morning and 42 km/h in the afternoon. Add 35
  minutes per truck and 20 per stop. Time affects cost. The simulator
  does not check exact arrival times or driver shifts.
* **Hourly forecast.** Give each store a morning share between 40% and
  60%. Within each half-day use the six relative weights from
  :doc:`forecast`. Rounding cumulative volumes preserves the daily
  totals to the hundredth of a container.
* **Orders.** Allocate each slot's forecast across 100 training weeks
  by multinomial sampling with a shared daily lognormal shock. This
  preserves each slot's forecast mean exactly. Generate 100 validation
  and 100 test weeks independently by conditional Poisson sampling.
  The daily shock has mean one and log standard deviation 0.20.
  Reuse the same test orders across policies and network layouts.

For example, inspect the first synthetic store on Monday in problem 1.

.. code-block:: python

   from tutorial.albert_heijn_207 import geography, hourly, panels

   week = panels()["persistent"][0]
   km, afternoon, groups = geography(65)
   print(hourly(week)[0, :, 0] / 100)
   print(km[0, -1], afternoon[0])  # depot distance and afternoon eligibility

What changes at full scale?
----------------------------

Enumerating all subsets of 207 stores is impractical. Keep every
single store and each pair where either store is among the other's
four nearest neighbours. For each group solve the cyclic scheduling
problem with up to three slots between visits. Use the direct and
shared shipment optimizer from :doc:`mixed`. Select groups by binary
optimization with one equality per store requiring exactly one group.
The solver optimizes over this restricted list. It can miss useful
distant pairs and groups of three or more.

Compare four rules. **Fixed** visits every morning. **Joint** chooses
visit times and groups to minimize regular cost at the mean forecast.
**Buffer** adds half a training standard deviation per store and
interval before booking. This adapts the earlier route buffer to split
loads. **Scenario** minimizes regular plus average hired cost on the
training orders. All four use the same dispatcher. Pay 1.5 times the
regular rate for extra trucks. Each plan is checked for group membership,
window eligibility, capacity and exact cyclic coverage before PyCimba
reveals the test orders.

.. csv-table:: Mean simulated weekly cost including overflow, before standby
   :header: "Network", "Fixed", "Joint", "Buffer", "Scenario"

   Compact, 182479, 166367, 166855, 161251
   Regional, 228099, 207565, 208865, 202023
   Wide, 294685, 270023, 271549, 261842

Each cell averages the six problem and panel combinations. Relative
to joint planning, scenario planning saves 3.08%, 2.67% and 3.03%
respectively. On the regional network it adds about 6,237 units to
planned cost and removes about 11,778 in expected hiring charges.

In the CSV, ``vs_joint`` and ``vs_fixed`` subtract the comparator on
the same test week. Add and subtract ``joint_half_width`` or
``half_width`` respectively for an approximate 95% paired interval.
All 18 scenario versus joint intervals lie below zero. They are
pointwise Monte Carlo intervals conditional on the fitted schedules.
They do not quantify uncertainty about geography or store identities.

Compare with Gaur and Fisher
------------------------------

Use the **planned** bill for the historical comparison. Table 2 reports
the inventory routing solutions. Its E column does not give the cost
of our simulated emergency dispatches.

.. figure:: weekly_cost.svg
   :alt: Scenario planned costs are lower than E on compact and regional layouts and higher on the wide layout.

   Cost components use the inferred rates in :doc:`evidence` of 0.60
   per kilometre and 50 per hour. Historical totals use Table 2.

.. csv-table:: Mean weekly plans before overflow
   :header: "Plan", "Trips", "Kilometres", "Minutes", "Cost"

   Published E, 713.0, 60578, 199921, 202948
   Compact scenario, 804.2, 60791, 130525, 145245
   Regional scenario, 803.2, 82828, 158859, 182079
   Wide scenario, 805.0, 115578, 200582, 236499

The compact plan travels almost the same distance as E but consumes
about 69,400 fewer minutes despite running more trips. This points
to the time assumptions. On the regional network, adding only about
31 minutes per planned trip would erase the apparent cost advantage,
holding the routes fixed. On the wide network, scenario planning
already costs more than E. These are different instances, so none
of the differences establishes an improvement on the historical routes.

The closest timing comparison is B to D in
`Table 2 <https://pubsonline.informs.org/doi/epdf/10.1287/opre.1040.0150>`_.
Both limit groups to two stops. Their mean cost falls from 224,437 to
210,787, a 6.08% reduction. Our regional fixed and joint plans fall
from 203,003 to 175,842 before overflow. Our fixed appointments are
daily mornings, while B keeps the retailer's actual appointments.
Our pairs also stay fixed across the week. The two percentages
therefore describe different amounts of scheduling freedom.

Which dispatch rule uses one reservation best?
------------------------------------------------

Freeze each plan's emergency routes and apply one rate discount per
week. At each slot the highest-priced hired trip is eligible. Greedy
takes the first opportunity. CFA selects a threshold from 0 to 500
in steps of 100 on validation weeks and releases it in the final
slot. DLA rolls later decisions forward on training weeks. VFA values
keeping the credit by averaging the better of the current offer and
the estimated continuation value, working backwards.

For the 18 scenario plans the average gross weekly savings are 126.70
for greedy, 141.06 for CFA, 148.77 for DLA and 147.93 for VFA.
These are the four final policy columns before the paper references
in the CSV. At a fee of 120, DLA saves 28.77 net on average. Its
small lead over VFA is a sample result. This comparison fixes one
reservation and leaves truck leasing and depot workload outside the
objective.

**Decision for a pilot.** Test scenario booking against the joint
mean plan with matched actual orders. Record loading, travel and
service times before claiming a fleet saving. The historical comparison
shows why those minutes matter as much as the route list.

Return to the frozen calibration in :doc:`joint` to choose the weekly
plan and the operating policies together.
