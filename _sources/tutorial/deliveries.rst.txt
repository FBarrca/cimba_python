Truck positioning in urban retail distribution
==============================================

A chilled drinks distributor supplies 64 convenience stores from one depot.
Its 12 drivers receive their next assignment when a store orders. Between
orders, a driver with stock on board waits at the last delivery address.

That practice leaves the fleet exposed to a predictable shift in demand.
At 10:00, customers north of the river request about five times as many
cases as those to the south. By 16:00 the position is reversed. The dispatch manager
already receives stock counts every five minutes. The decision is whether
to use those counts to move available trucks before stores order.

This case examines that decision in a simulated distribution network.
The locations, demand and costs are synthetic. The analysis holds the
fleet and ordering terms fixed, then tests two changes that would require
approval beyond the dispatch desk.

Distribution operations
-----------------------

The depot loads each truck with 60 cases. A store orders ten cases when
its stock falls to three or fewer. A truck can therefore complete six
deliveries before it returns to the depot. Reloading takes ten minutes
at one of two bays. When both bays are occupied, returning trucks queue.

.. figure:: ../static/delivery_map.svg
   :alt: The depot serves 32 stores on either bank. Northern demand peaks at 176 cases per hour at 10:00 and southern demand at 173 at 16:00.
   :width: 100%

   Figure 1. Store locations and mean customer demand by trading hour over
   60 simulated days. Each street segment represents 1 km. The highlighted
   routes show the alternatives for one available truck at 16:10.

Consider the truck at intersection 66 in Figure 1. Store 67 is one
kilometer east and has six cases left. Store 74 is three kilometers away
and has five. Neither has ordered. With five minutes to unload and five
to seven and a half minutes per kilometer, a delivery from 66 would take
10–12.5 minutes to reach the shelf at 67 and 20–27.5 minutes at 74.

The two stores have the same reorder point. Yet at 74, three cases may
have to cover twice as much selling time. Once the shelf empties, further
demand is lost. Sending the truck toward 74 reduces that exposure at the
expense of 67. After one block south the truck is two kilometers from
each store.

For the dispatch manager, the evidence supports a trial of early
positioning, subject to a check on travel times. The simulated reduction
in daily cost was €414. Of that amount, €346 came from anticipating
orders using average demand and €68 from adding a forecast buffer.

The sequential decision
-----------------------

In :doc:`sequential decision analytics <framing>` (SDA), a policy specifies
an action for each state the dispatcher may encounter. The distinction
between a positioning move and a delivery matters here. An early move
commits the driver for five minutes. Accepting an order commits the
driver until unloading is complete, and through reloading if the truck
is empty.

.. list-table:: Table 1. Specification of the dispatch problem
   :widths: 23 77
   :class: input-choices

   * - State
     - Time of day, store inventories, outstanding orders and their ages,
       assigned deliveries, truck positions, remaining loads and availability.
   * - Decision
     - Assign available trucks to open orders, move them one block toward
       a prospective order, or leave them in place.
   * - New information
     - Customer demand at each store and travel times on delivery and return trips.
   * - Transition
     - Sales deplete stock. Each delivery transfers ten cases from
       truck to store. Truck movements change the distances to the next orders.
   * - Objective
     - Minimize expected operating cost over five trading days, reported in euros per day.

The cost model charges €315 per truck and driver per day, €0.85 per
kilometer and €0.12 per case per day on the shelf. A lost sale costs €12 in foregone
contribution per case. Each open order incurs €0.50 per five minutes. The latter is a service penalty. It values delay
even when the store has enough stock to continue selling.

Dispatch policies
-----------------

All four policies give open orders priority. The dispatcher solves one
assignment problem every five minutes using HiGHS. Each available truck
can serve at most one store and each store can receive at most one truck.
For open orders the score favors short trips, older requests and lower
remaining stock.

The **reactive policy** stops there. The other three policies also
consider stores that have yet to order. They use the same history and
assignment constraints. They differ in how they estimate the time of
the next order.

Mean demand and the forecast buffer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Let :math:`I_s` denote stock at store :math:`s`, and let
:math:`\bar D_s(k)` be mean cumulative demand over the next :math:`k`
five-minute intervals, measured from the same time of day in the historical
sample. For horizon :math:`H` and buffer :math:`b`, the predicted order time is

.. math::

   \tau_s(b,H) = \min\{k \in \{1,\ldots,H\} :
   \bar D_s(k) + b \ge I_s - 3\}.

If the set is empty, the dispatcher excludes the store. Setting :math:`b=0`
gives the **mean forecast policy**. A positive :math:`b` gives the
**buffered policy**. The store still orders at three cases. Only the
dispatcher's estimate of when to start moving changes.

At 16:10, store 67 needs three more sales to order. Mean demand over the
next 30 minutes is 2.55 cases. The unbuffered policy therefore excludes
67 even though demand reached three cases on 28 of the 60 historical days.

There are two ways to include 67. Extending the horizon to 35 minutes
reveals mean demand of 3.07 cases and predicts an order at 16:45.
Keeping the 30-minute horizon and adding half a case predicts an order
at 16:40. The horizon determines which future intervals are considered.
The buffer can advance an order within those intervals.

.. _use-the-odds:

Empirical order probabilities
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The **empirical policy** applies the reorder threshold to each historical
day separately. At store 67 this gives a probability of 28/60 for an
order within 30 minutes. At store 74 the corresponding probability is
55/60. These are separate events. Both stores can order in the same interval.

Let :math:`d` be the number of driving steps to the store, one per
kilometer in the scoring rule. Let :math:`p` be the
probability of an order within the horizon and :math:`m` the mean number
of steps to the order on days when it occurs. The assignment score is

.. math::

   V(d,p,m) = 0.50\,p(20-d-m) - 0.85(1-p)d.

The first term favors short trips and imminent orders. The reference of 20 steps
exceeds the longest trip on the grid (18 steps) and sets the scale of that
benefit. The second term charges the full distance if no order arrives.
For the two deterministic forecasts, a predicted order has :math:`p=1`
and :math:`m=\tau_s`. An idle truck can always stay put for a score of zero.

At 74 the 55 observed order times sum to 171 steps. Substituting
:math:`d=3`, :math:`p=55/60` and :math:`m=171/55` gives a score of 6.15.
Table 2 shows how the choice changes when the same truck is available
to either store.

.. csv-table:: Table 2. Assignment scores at 16:10 with a 30-minute horizon
   :header: "Forecast", "Store 67", "Store 74", "First move"
   :widths: 37 18 18 27
   :class: input-choices

   Mean demand,Excluded,6.50,South
   Mean + 0.5 case,6.50,7.00,South
   Mean + 3 cases,9.00,8.00,East
   Empirical probability,2.92,6.15,South

The half-case buffer matters if another driver takes 74. In that case
the truck at 66 moves east instead of waiting. A three-case buffer has
a different effect. Both stores appear to order in the first interval,
so distance alone determines the assignment. The truck goes east even
when 74 remains uncovered.

The score is a :doc:`cost function approximation <wind_battery>` (CFA).
It values a move using a simplified account of its consequences. For
example, it charges three kilometers for an unsuccessful trip to 74
although the dispatcher can redirect the truck after one. A
:doc:`direct lookahead <lookahead>` would carry each candidate position
into subsequent dispatch decisions and compare the resulting costs.
Here only the order forecast extends beyond the current assignment.

Experimental design
-------------------

The simulation covers five consecutive ten-hour trading days beginning
at 08:00. Within each hour, the model draws demand from a Poisson
distribution with a rate that varies by store and hour. A common
lognormal multiplier makes busy hours affect the entire network.
Each replication starts with the same store inventories and a fully
loaded fleet at the depot.

The experiment separates estimation, policy selection and evaluation.

* **Estimation.** A fixed history of 60 trading days supplies the demand
  paths for all three predictive policies.
* **Selection.** On 30 simulated weeks, the dispatcher tests five buffers
  (0, 0.5, 1, 2 and 3 cases) at horizons of 20, 30 and 45 minutes.
  The selection criterion is mean operating cost under repeated dispatch.
* **Evaluation.** The selected buffer and horizon are fixed before
  comparing all four policies on 100 new weeks. Each policy encounters
  the same demand within a week. Traffic draws follow trip order, so
  different assignments can expose drivers to different delays.

.. figure:: ../static/delivery_buffers.svg
   :alt: Each horizon yields its highest mean saving at a buffer of half a case.
   :width: 100%
   :figclass: forecast-plot

   Figure 2. Daily savings relative to reactive dispatch in the 30
   selection weeks. Each point represents a separate policy.

Half a case gave the lowest sample cost at each horizon. With that
buffer the 45-minute horizon saved €419 per day against reactive dispatch,
compared with €405 at 30 minutes. We retained 45 minutes for all three
predictive policies. The small gap between the two best settings gives
little basis for treating 45 minutes as a precise optimum.

Both the unbuffered mean and empirical policies performed best at
30 minutes in the selection sample. Holding the horizon at 45 minutes
isolates the effect of changing the forecast rule. It leaves open how
the three policies would compare if each used its own preferred horizon.

Results
-------

.. csv-table:: Table 3. Performance over 100 evaluation weeks
   :header: "Policy", "Fill rate", "Wait (min)", "Km/day", "Cost (€/day)"
   :widths: 32 16 17 15 20
   :class: input-choices

   Reactive,96.4%,33.3,637,5601
   Mean demand,97.9%,25.1,724,5255
   Buffered mean,98.1%,23.5,706,5187
   Empirical probability,98.1%,24.1,707,5200

Fill rate is the fraction of requested cases sold. Waiting time is
estimated from the total five-minute intervals with open orders divided
by completed deliveries. Orders still open at the end of the week
contribute to waiting time but do not enter the delivery count.

The buffered policy reduced daily cost by €413.52 relative to reactive
dispatch. Of this saving, €345.57 was already available from positioning
against the mean forecast. **The incremental value of the half-case
buffer was €67.96 per day.** It reduced cost in 79 of the 100 weeks.

.. csv-table:: Table 4. Paired savings from the buffered policy, euros per day
   :header: "Comparator", "Mean saving", "Standard error", "95% interval"
   :widths: 32 21 21 26
   :class: input-choices

   Reactive,413.52,10.87,391.95 to 435.10
   Mean demand,67.96,8.80,50.49 to 85.42
   Empirical probability,12.28,10.74,−9.03 to 33.60

Each observation is the difference in daily cost between two policies
in the same simulated week. The intervals use a paired Student's
:math:`t` calculation with 99 degrees of freedom. They measure simulation
uncertainty conditional on the fixed history and model parameters.
The comparison with empirical probabilities admits both a small loss
and a gain from buffering.

The change in mileage helps explain the result. Relative to the mean
forecast, the buffered policy drove 14 additional kilometers per day
before orders arrived, but about 32 fewer kilometers on deliveries and
depot returns. Total mileage fell by 18 km. At the assumed prices,
the daily savings comprised €29.52 in lost sales, €23.52 in waiting
penalties and €15.35 in driving, offset by €0.44 in additional inventory
cost. Components are rounded independently.

The distinction between modeled cost and cash expenditure matters.
Of the €413.52 reduction relative to reactive dispatch, €142.22 comes
from the assigned value of waiting. If management values service only
through lost contribution, removing the waiting charge from the same
trips reduces the estimated benefit to €271.31 per day. The incremental
benefit of buffering falls to €44.44. This calculation holds the
dispatch decisions fixed.

Inventory and fleet capacity
----------------------------

The dispatch manager can change positioning rules without changing
store contracts or fleet size. The operations director has two further
options. Stores could order when five cases remain, or the distributor
could hire a thirteenth truck and driver. We evaluated each change
separately against the unbuffered 45-minute forecast on 50 additional
weeks.

.. csv-table:: Table 5. Changes to the operating policy, 50 additional weeks
   :header: "Change", "Fill rate", "Wait (min)", "Daily saving ± SE"
   :widths: 39 15 17 29
   :class: input-choices

   No change,98.2%,24.4,—
   Half-case forecast buffer,98.4%,22.6,€73 ± 14
   Order at five cases,99.3%,26.3,€146 ± 16
   Add one truck,99.0%,20.3,−€105 ± 15

Earlier orders increased measured waiting time by 1.9 minutes, yet
reduced the proportion of demand lost from 1.8% to 0.7%. The distinction
is operationally important. A store that orders earlier can wait longer
for a truck while continuing to serve customers. The additional truck
produced the shortest waits, but its operating cost exceeded the value
of improved service. Earlier ordering merits a separate trial. Its €146
saving cannot be added to the €68 buffer effect because earlier orders
also change which trucks remain available for positioning.

Implications for a field trial
------------------------------

Before committing trucks to a pilot, replay both policies with the
same travel-time model. The simulation allows idle trucks to cover
one kilometer in exactly five minutes. Delivery and depot trips take
up to 50% longer in traffic. This asymmetry may overstate the benefit
of early movement. The replay should use observed travel times by
district and hour for all trips.

Sales records omit customers who leave empty-handed. Before assigning
policies, estimate :doc:`unmet demand <retail/history>` using stockout
times and sales during comparable in-stock periods at the same store.
Fix the estimation procedure in advance and use it across all trial
groups. Report sensitivity to the imputed volume, since it affects
both fill rate and lost contribution.

If the travel-time replay supports a pilot, group comparable weeks by
opening inventory, fleet availability and expected demand. Within
each group of three weeks, randomly assign one week each to reactive
dispatch, mean demand and buffered mean demand. Assign the entire
fleet to one policy at a time. Randomizing drivers individually would
allow one group's positioning decisions to change the orders available
to the other.

The comparison with reactive dispatch measures the total benefit of
changing practice. The comparison with mean demand isolates the buffer.
Record daily cost, fill rate and the distance driven before each
reassignment. The last measure helps identify districts where drivers
frequently reverse course.

The model omits overnight operations, driver breaks and changes in
demand patterns between estimation and evaluation. The estimates
describe the specified network and prices. The field trial would
establish whether those estimates transfer to an operating fleet.

Reproduction and reading
------------------------

The :download:`model <../../tutorial/deliveries.py>` runs the three
experiments from the repository root. The
:download:`companion notebook <../../tutorial/deliveries.ipynb>`
uses smaller samples for interactive work (:doc:`setup <notebooks>`).

.. code-block:: console

   $ uv run --extra highs python -m tutorial.deliveries tune
   $ uv run --extra highs python -m tutorial.deliveries compare
   $ uv run --extra highs python -m tutorial.deliveries slack

The distinction between the decision problem and the policy follows
Bit Bros' `The Sequential Decision Toolbelt
<https://bitbros.consulting/insights/sequential-decision-toolbelt/>`_.
For the use of simulation to select policy parameters, see
`Cost Functions Are Policy Knobs
<https://bitbros.consulting/insights/cost-functions-are-policy-knobs/>`_.
