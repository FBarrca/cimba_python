How much service can the depot promise?
=======================================

The first four policies fill about three quarters of requests from reusable
stock. Two effects matter. The depot cannot release enough containers early
in the calendar, and the original rules sometimes prefer to pay €16 for a
substitute rather than send a truck costing hundreds of euros. A buffer
can also send scarce stock to a later need while another supplier runs out
tomorrow. Fill here measures reusable packaging, so a substitution counts
as a miss even though it covers the production requirement.

Bound the opportunity first
---------------------------

All sites open with the published ``initial_inventory``, which is zero.
On each morning compare cumulative requirements with the region's
cumulative releases **through yesterday**. Even with perfect information,
instant pooling among suppliers and free freight, the largest positive
difference is a lower bound on total substitutes.

On 31 May, the fifth morning, cumulative planned requirements are
83 + 59 + 0 + 0 + 141 = 283 units. Only the 116 units of the first
release could have arrived. That day's share of 161 is too late. The peak
deficit of 167 limits reusable fill to 1 − 167 / 1,286 = **87.01%** on the
issued plan. The first morning's 83 misses are already included in the 167.

The simulator calculates the same bound separately for each synthetic
path. Across 512 new paths the mean ceiling is **87.32%** (95% interval
87.21–87.44%). This is an optimistic bound, not a forecast of achievable
service. A mean much above 85% would require reconsidering the inputs, for
example by securing opening stock or earlier releases.

Give urgent needs priority
--------------------------

We use **80% mean reusable fill** as an illustrative requirement. No
service commitment is supplied in the data. The expanded search adds
a priority rule to the 21 single-forecast settings in :doc:`evidence`.
The sampled lookahead is not in this menu.

#. Form targets from the original plan using 1, 3, 5 or 10 days of cover
   and a buffer of 0, 1, 3, 6 or 12 average days. Keep tonight's stock cap.
#. Reserve available depot units for outstanding planned needs in due-date
   order, breaking same-day ties by supplier array order (nearest first).
   Allocate any remainder toward buffers. Reservations bound the quantities
   proposed to the route builder. Unsent units stay at the depot.
#. Add a priority premium of €50, €150 or €400 per unit that protects
   tomorrow's uncovered plan to the route gain. This changes which trucks
   are worth dispatching. Only the original charges enter simulated cost.

The premium shapes the decisions. The **constraint** separately determines
whether a policy qualifies. For a finite menu, evaluate every candidate
with the same PyCimba optimization study and choose the least expensive
feasible result. Return no recommendation if none qualifies.

.. code-block:: python

   from tutorial.renault.service import optimize, select, validate

   rows = optimize(target=0.80)
   winner = select(rows)
   if winner is not None:
       designs, results = validate(rows)
       print(winner, results.fill.mean()[2])

Inside :download:`service.py <../../../tutorial/renault/service.py>`,
the study uses the per-trajectory fraction directly.

.. code-block:: python

   study = cb.Optimization(
       m, minimize=lambda r: r[m].total, window=WINDOW, seed=8123,
       replications=64,
       constraints={"fill": cb.Constraint(lambda r: r[m].fill, lower=0.80)},
   )

36 of 81 designs qualified on the 64 common tuning paths. The selected
rule uses 10 days of cover, one buffer day and a €150 priority premium.
No design qualified at 85%. The highest tuning mean was 83.88%, about
3.4 points below the ceiling.

Separate better decisions from the price of service
---------------------------------------------------

Freeze the old combined rule, the cheapest design in the expanded menu
ignoring feasibility, and the cheapest feasible design. Re-evaluate on
512 matched paths with seed 93217 at the regional share. These are fresh
paths, so the first row differs slightly from the earlier experiment.

.. list-table::
   :header-rows: 1

   * - Policy
     - Mean cost
     - Mean fill
     - 95% interval for mean fill
   * - Original combined
     - €26,960
     - 73.86%
     - 73.72–74.00%
   * - New rule, €50 priority
     - €22,986
     - 78.67%
     - 78.55–78.80%
   * - New rule, €150 priority
     - €27,017
     - 82.41%
     - 82.29–82.53%

The new rule improves on the original in both respects: at a €50 premium
it is €3,974 cheaper and fills 4.8 points more. Both new designs use the
same cover and buffer. Enforcing the floor raises mean cost by **€4,031**
per 21 days (paired 95% interval €3,857–€4,205) compared with the expanded
cost minimum. The higher premium increases freight by €4,719 and saves
€748 in substitutes. Mean substituted units fall from 326.6 under the
original policy to 219.8 under the constrained rule, including 79.7
unavoidable on the first morning. The constrained rule costs about the same
as the original combined policy and fills 8.5 points more.

**488 of 512 paths (95.3%)** reached 80% fill individually. This
constraint applies to the mean of path fill fractions. A promise to meet
the threshold in a given fraction of periods needs a different measure,
such as the mean of a per-path success indicator. Neither measure ensures
service at each supplier.

Run ``uv run --extra optimize --extra stats python -m tutorial.renault.service``
or use section 7 of the :download:`notebook <../../../tutorial/renault.ipynb>`.

The ceiling above depends on empty opening stocks. Next, :doc:`opening`
reconstructs the previous evening and tests a higher service requirement.
