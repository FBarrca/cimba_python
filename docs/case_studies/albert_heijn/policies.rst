Design and compare policies
===========================

Fit forecasts, scenario costs and rollouts on 52 recorded training weeks
(seed 10). Choose parameters in one experiment of 1,000 generated weeks
(seed 11). Then test once on 10,000 new weeks (seed 12). In each
experiment, every policy is a design point facing the same weeks.

Plan the week
-------------

Each group's repeating timetable is a shortest cycle. Draw an arc from
slot *t* to slot *t + d* for every visit that can cover *d* ≤ 3 slots,
priced by its trip cost. A path that returns to its start one week later
is a feasible timetable. The tests check this against Figure 3 of the
paper.

.. literalinclude:: ../../../tutorial/albert_heijn.py
   :pyobject: cycle

Solve the cycle for every single store and pair, then choose the cheapest
of the 26 partitions of five stores. Four planning policies differ only
in the trip cost and the capacity constraint.

* **Fixed times (PFA).** Deliver at the start of each trading day and
  optimize only the grouping.
* **Joint.** Optimize groups and times on mean loads.
* **Buffered (CFA).** Reserve *z* standard deviations of forecast error
  on each truck. Choose *z* on validation weeks.
* **Scenario (DLA).** Add the expected cost of extra trips on the
  training weeks to every arc.

.. csv-table:: Choosing the buffer on validation weeks
   :header: "Buffer z", "Planned trips", "Extra trips", "Weekly cost"

   0, 21, 2.65, 9782.7
   **0.5**, **22**, **1.98**, **9602.8**
   1, 23, 1.52, 9977.7
   2, 30, 0.22, 11992.0

Minimizing extra trips would select *z* = 2 and add eight planned trips
per week. The objective must include both kinds of cost.

.. csv-table:: Test on 10,000 new weeks
   :header: "Policy", "Planned trips", "Planned cost", "Extra trips", "Weekly cost"

   Fixed times, 24, 10869.6, 1.93, 12369.1
   Joint, 21, 8240.9, 2.66, 9776.3
   Buffered, 22, 8275.1, 2.00, 9607.0
   Scenario, 21, 8240.9, 2.30, 9472.1

Letting the planner choose delivery times saves more than any buffer.
The scenario plan has the same mileage as the joint plan but different
visit times. It has more extra trips than the buffered plan, yet they
are shorter, so they cost less. The paired difference from the buffered
plan is −134.9 ± 17.8 per week (95%). Freeze the plans and rerun them
on 10,000 weeks for each of the paper's three demand profiles. The
scenario plan costs 1.4% to 1.6% less than the tuned buffer every time.
Pairing matters. Without common weeks the test interval would be ±31.4,
so matching ±17.8 would take about three times as many replications.

Dispatch the day
----------------

Freeze the buffered timetable and give the dispatcher one standby trip
per week at the regular rate.

* **Greedy (PFA).** Use it on the first overflow.
* **Tuned threshold (CFA).** Use it only on a tour of at least 200.
  On validation weeks, 200 and 400 tie, and we keep the lower value.
  The threshold drops to zero in the last slot.
* **Rollout (DLA).** Use it when the current tour is at least as long as
  the tour it would cover later in the week, averaged over training weeks.

.. literalinclude:: ../../../tutorial/albert_heijn.py
   :pyobject: continuation

The rollout runs backwards once and produces one threshold per slot. All
three rules are values bound to the same ``threshold`` input.

.. csv-table:: Weekly cost on the buffered timetable
   :header: "Dispatch rule", "Test weeks", "Volatility raised from 0.20 to 0.35"

   Hire every extra truck, 9607.02, 10067.94
   Greedy, 9412.51, 9862.88
   Tuned threshold, 9377.56, 9813.85
   Rollout, 9379.04, 9816.09

Standby saves about 229 per week against always hiring, so a weekly
reservation fee above that would cancel its value. Holding standby back
for longer tours adds 35.0 ± 2.1 per week, rising to 49.0 ± 2.3 under
stress. The tuned rule and the rollout are within two units, and the
ranking survives the stress test.

**Exercise.** Lower ``PREMIUM`` in ``tutorial/albert_heijn.py`` towards
one and rerun ``python -m tutorial.albert_heijn``. Does the same buffer
win? What is standby worth when both rates are equal?

:doc:`scale` applies the planning ideas to 207 stores.
