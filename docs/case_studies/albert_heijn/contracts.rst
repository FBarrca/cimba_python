Choose capacity and dispatch together
=======================================

The dispatcher wants one more reserved trip. The planner argues that
a different timetable would remove the need for it. To compare their
proposals fairly, charge both the weekly reservation **and** the cost of
driving each trip. A reservation buys access to the regular rate. It
does not pay for the mileage.

This final experiment is a teaching extension. Its 120-unit weekly fee
per reservation is an assumption. No such fee is attributed to Albert
Heijn. The separate depot shift score stays outside the weekly bill.

What is the next reservation worth?
------------------------------------

A current overflow trip of length 400 costs 600 hired or 400 reserved.
Using a reservation saves 200. With one left, waiting might be better.
With three left, spending one can be sensible even if a longer trip
is likely later. A single threshold for the entire week misses both
the time remaining and the number of reservations still available.

For each slot, estimate the future saving from one, two and three
remaining reservations. Use tour lengths as units because every
discount has the same factor of 0.5. Work backwards from zero future
value at closing. In each training week, pool the current overflow
lengths with the marginal values of keeping reservations. Sort them
and average the largest, second largest and third largest separately
across weeks. These become the continuation values one slot earlier.

.. literalinclude:: ../../../tutorial/albert_heijn_levels.py
   :pyobject: marginal_values

This **value function approximation** keeps time and capacity as the
state used to value the future. It ignores information about later
orders conveyed by the current shock. In the live simulation, spend
the least valuable remaining reservation on the longest current
overflow if the immediate saving justifies it. Repeat until no
eligible trip remains. A trip needing two extra trucks offers two
opportunities. The simulator resets the count only at the next week.

Search over the decisions
-------------------------

.. literalinclude:: ../../../tutorial/albert_heijn_levels.py
   :pyobject: menu

Use the seven one-truck timetable candidates from :doc:`lookahead`. One fixes visit times, five use the
buffer grid including zero, and one prices overflow from training
scenarios. For each timetable, compare hiring everything with reserving
one, two or three trips under greedy dispatch or the value rule.
That gives 49 candidate combinations. Each receives the same 100
validation weeks. For every candidate add the fee times the number
reserved, including any that expire unused.

.. code-block:: python

   from tutorial.albert_heijn_levels import choose, menu, weeks

   options = menu(weeks(10, 52), weeks(11, 100))
   for fee in (0, 60, 120, 180, 300):
       print(fee, choose(options, fee))

.. csv-table:: Decisions chosen on validation weeks
   :header: "Fee per trip", "Reserved", "Dispatch", "Weekly cost including fees"

   0, 3, Value rule, 9132.12
   60, 2, Value rule, 9306.32
   120, 1, Value rule, 9411.04
   180, 1, Value rule, 9471.04
   300, 0, Hire all, 9512.49

The scenario timetable wins at each price. At 120, choose **one
reservation and value-based dispatch**. This is the best validation
combination among the candidates. Reoptimizing every possible
timetable with the contract inside its objective could change the result.

Test the recommendation
-----------------------

Freeze that choice. Run ``python -m tutorial.albert_heijn_levels``.
The :download:`experiment <../../../tutorial/albert_heijn_levels.py>`
uses 3,000 fresh simulated weeks (seed 21, problem 1 profile).
Here are the results with the same timetable and a fee of 120.

.. csv-table::
   :header: "Reserved", "Rule", "Mean used", "Mean weekly cost"

   0, Hire all, 0.00, 9503.74
   1, Greedy, 0.86, 9426.95
   1, Value rule, 0.79, 9406.16
   2, Value rule, 1.33, 9419.81
   3, Value rule, 1.79, 9489.23

The selected policy saves **97.58 units per week** against hiring all
overflow, with a paired approximate 95% interval of 92.12 to 103.04.
It uses fewer reservations than greedy dispatch because it sometimes
declines short trips. An unused booking can be the outcome of a good
decision made before the rest of the orders were known.

**Return to Friday.** If the appointment is still negotiable, reconsider
the next delivery time. If the loads are known but trucks have not yet
been assigned, solve the direct versus shared problem. If the tour is
committed, compare the cost of hiring with the future value of standby.
Each recommendation depends on what the decision maker can still change.

Before comparing policies on all 207 stores, check how closely the
network reproduces the published plans in :doc:`calibration`.
