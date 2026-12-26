Design and compare policies
===========================

Fit everything on 52 training weeks (seed 10). Choose parameters on 100
validation weeks (seed 11). Test once on 500 new weeks (seed 12). All
policies face the same orders in each week.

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

   0, 21, 2.67, 9774.6
   **0.5**, **22**, **1.99**, **9654.5**
   1, 23, 1.48, 9961.8
   2, 30, 0.24, 11993.3

Minimizing extra trips would select *z* = 2 and add eight planned trips
per week. The objective must include both kinds of cost.

.. csv-table:: Test on 500 new weeks
   :header: "Policy", "Planned trips", "Planned cost", "Extra trips", "Weekly cost"

   Fixed times, 24, 10869.6, 1.98, 12410.5
   Joint, 21, 8240.9, 2.81, 9854.0
   Buffered, 22, 8275.1, 2.08, 9655.8
   Scenario, 21, 8240.9, 2.51, 9586.1

Letting the planner choose delivery times saves more than any buffer.
The scenario plan has the same mileage as the joint plan but different
visit times. It has more extra trips than the buffered plan, yet they
are shorter, so they cost less. Over 500 weeks, the paired difference
from the buffered plan is −69.6 ± 85.4, inconclusive. Because the model
is fast, we can afford a larger check. On 3,000 fresh weeks for each of
the paper's three demand profiles, the scenario plan costs 1.5% to 1.9%
less than the tuned buffer. Every paired 95% interval excludes zero,
for example −141.9 ± 32.5 per week for profile 1.

Dispatch the day
----------------

Freeze the buffered timetable and give the dispatcher one standby trip
per week at the regular rate.

* **Greedy (PFA).** Use it on the first overflow.
* **Tuned threshold (CFA).** Use it only on a tour of at least 200,
  selected on validation weeks. The threshold drops to zero in the last
  slot.
* **Rollout (DLA).** Use it when the current tour is at least as long as
  the tour it would cover later in the week, averaged over training weeks.

.. literalinclude:: ../../../tutorial/albert_heijn.py
   :pyobject: continuation

The rollout runs backwards once and produces one threshold per slot. All
three rules are values bound to the same ``threshold`` input.

.. csv-table:: Weekly cost on the buffered timetable
   :header: "Dispatch rule", "Test weeks", "Volatility raised from 0.20 to 0.35"

   Hire every extra truck, 9655.78, 10121.09
   Greedy, 9453.34, 9909.72
   Tuned threshold, 9416.89, 9862.04
   Rollout, 9420.12, 9865.94

Standby saves about 239 per week against always hiring, so a weekly
reservation fee above that would cancel its value. Holding standby
back for longer tours adds about 36 per week. The tuned rule and the
rollout are nearly tied, and the ranking survives the stress test.

**Exercise.** Lower ``PREMIUM`` in ``tutorial/albert_heijn.py`` towards
one and rerun ``python -m tutorial.albert_heijn``. Does the same buffer
win? What is standby worth when both rates are equal?

:doc:`scale` applies the planning ideas to 207 stores.
