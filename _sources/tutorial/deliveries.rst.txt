Preventing afternoon stockouts in retail distribution
=====================================================

At 14:00 a fulfillment manager has time to investigate five products before
the afternoon rush. Which five should the manager check? The products
with the highest morning sales are an obvious starting point. But a
fast seller with ample stock may be less exposed than a slower seller
that regularly runs out before the next delivery.

The first part of this case tests that choice against hourly records
from Dingdong's **FreshRetailNet-50K** dataset. These records describe
online grocery sales and warehouse availability. The term *store*
denotes a fulfillment location in the published data. The second asks what a
distributor could do with advance warning. Would earlier orders protect
more sales than an additional truck?

The distinction matters for interpreting the evidence. The public data
record when products were unavailable. They contain neither delivery
logs nor the quantities customers would have bought during a stockout.
We can count how many flagged products appear on a review list. Estimating the
effect of a new dispatch policy requires a separate model.

Selecting products for review
------------------------------

The published data cover 50,000 store–product pairs at 898 stores in
18 Chinese cities. We used the 90 days from 28 March through 25 June 2024 to
estimate risk, then held the estimates fixed for the seven days from
26 June through 2 July. The 14:00 decision time and five-check limit
are study assumptions. They do not describe Dingdong's procedures.

An item qualified for review if the store recorded no stockout for
that item in the 13:00–14:00 interval. Each rule selected up to five
eligible products per store per day. The **sales rule** ranked products
by units sold from 06:00 to 14:00, using the normalized quantities in
the dataset. The **risk rule** ranked them by the fraction of eligible
historical days with at least one stockout flag from 14:00 to 18:00.
Product ID broke ties. Neither rule used the afternoon's sales or
availability to make its selection.

On 26 June at store 0, product 740 ranked 47th by morning sales and
second by stockout risk. Its first afternoon stockout flag appeared
at 17:00. Product 70 led morning sales but had no flag until 19:00.
Product 600, the highest-risk item, had no flag during the four-hour
window. The choice of review horizon therefore changes what counts as
a useful alert.

.. csv-table:: Observed stockouts among products selected for review
   :header: "Selection rule", "Checks", "Stockout by 18:00", "Share of checks", "First afternoon flag 15:00–18:00"
   :widths: 24 16 21 18 21
   :class: input-choices

   Morning sales,31375,6749,21.5%,5519
   Historical risk,31375,9003,28.7%,7749

The final column counts checks with no flag from 14:00 to 15:00 and
at least one flag in the following three hours. It excludes shortages
that may have developed before staff could act.

The risk rule identified 2,254 more affected store–product days at
the same workload, or one additional affected product per 14 checks. It identified more on each of the seven test days.
Of that difference, 2,230 came from items that remained unflagged in
the first hour. This provides a reason to test a 14:00 review with
store staff. It also sets a limit on its reach. There were 47,287
affected observations among 295,731 eligible store–product days.
The five-item risk list captured only 19.0% of them.

The advantage depends on how far ahead the manager needs to plan.
When we shortened both the historical and evaluation windows to
14:00–16:00, the risk rule identified 2,732 affected observations
against 2,583 for sales, a difference of just 149. Extending both
windows to 20:00 produced 12,555 against 9,740. A store that can only
act on imminent shortages should evaluate its own response window
before adopting the four-hour ranking.

A proposed review would reconcile the recorded balance with a physical
count, reservations against open orders and the next inbound shipment.
If inventory is already on site, staff can investigate a picking or
recording issue. If available stock will run out before the inbound
shipment, the manager can request earlier replenishment. The public
records do not reveal which action would have resolved each shortage.

The distribution decision
-------------------------

Consider a distributor supplying chilled drinks to 64 convenience
stores. A thirteenth truck and driver would cost €315 per trading day.
With €12 in contribution per case, the truck would have to recover
26.25 cases per day if other costs stayed constant. The relevant
quantity is the number of sales the additional driver could recover,
rather than the total number lost across the network.

The following simulation uses an illustrative network, demand process
and costs. It is independent of the Dingdong records. The distributor
has access to five-minute inventory counts and can change when stores
order, how dispatchers use those counts and how many drivers work.


From the depot to the shelf
---------------------------

Twelve trucks share one depot. Each carries 60 cases. A store places
an order for ten cases when its stock falls to three or fewer. Between
orders, drivers wait at their last delivery address. After six deliveries
a driver returns to the depot for a ten-minute reload. The depot has
two loading bays.

The distributor receives store inventory counts every five minutes.
At 10:00, customers north of the river request about five times as many
cases as customers to the south. By 16:00 that relationship has reversed.
Where trucks finish the morning round therefore matters for afternoon
service.

.. figure:: ../static/delivery_map.svg
   :alt: The depot serves 32 stores on either bank. Northern demand peaks at 176 cases per hour at 10:00 and southern demand at 173 at 16:00.
   :width: 100%

   Figure 1. Store locations and mean demand by trading hour over 60
   simulated days. Each street segment represents 1 km. The orange
   routes connect an available truck at 66 to stores 67 and 74.

How much protection does the reorder point provide?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At 16:10, a driver at 66 is one kilometer from store 67 and three from
store 74. Travel takes five to seven and a half minutes per kilometer.
With five minutes to unload, the earliest possible replenishment is
ten minutes away at 67 and twenty minutes away at 74.

Suppose store 74 orders with exactly three cases remaining. If customers
request four cases before unloading, the store loses one sale. For an
order placed with stock :math:`I` and demand :math:`D(L)` during a lead
time of :math:`L` minutes, the number of cases lost is
:math:`\max(0,D(L)-I)`.

.. csv-table:: Table 1. Days with demand exceeding available stock at store 74
   :header: "Time to shelf", "Three cases left", "Five cases left"
   :widths: 32 34 34
   :class: input-choices

   20 minutes,9 of 60,1 of 60
   30 minutes,26 of 60,4 of 60

The table replays the same 60 demand histories from 16:10, imposing a
fixed delivery time on each. It measures exposure at that hour, not
the frequency of stockouts among actual orders. Even at the shortest
feasible lead time, three cases would have been insufficient on nine
days. At five cases, only one day would have produced a lost sale.

For store 74, ordering earlier could protect sales even with no delay
in assigning a driver. It leaves out a network effect. When 74 orders earlier,
it may claim the driver that 67 will need in five minutes. The cost
comparison must therefore include all 64 stores.

The sequential decision
-----------------------

The operations director chooses the fleet size and agrees a reorder
point with the stores. Those decisions remain in force for the week.
The dispatcher then assigns trucks every five minutes under those
conditions. A store order commits the truck through unloading. Moving
toward a prospective order commits it for only one interval.

The :doc:`sequential decision analytics framework <framing>` (SDA)
separates the operating conditions from the decisions made as demand
unfolds. The same dispatch policy can then be evaluated with either
fleet size and either reorder point.

.. list-table:: Table 2. Specification of the dispatch problem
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

For the initial dispatch comparison the fleet remains at 12 and stores
order at three cases. Return to the driver at 66. In this example store
67 has six cases and store 74 has five. Neither has ordered. A move
south brings the driver one kilometer closer to 74 and one kilometer
farther from 67.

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
Table 3 shows how the choice changes when the same truck is available
to either store.

.. csv-table:: Table 3. Assignment scores at 16:10 with a 30-minute horizon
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

Dispatch performance with the existing fleet
--------------------------------------------

.. csv-table:: Table 4. Performance over 100 evaluation weeks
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

.. csv-table:: Table 5. Paired savings from the buffered policy, euros per day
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

The value of a thirteenth truck
-------------------------------

We evaluated eight operating plans on the same 50 additional weeks.
Each pair of rows holds the reorder point and dispatch rule fixed.
Reactive dispatch waits for orders. Buffered dispatch uses the same
45-minute horizon and half-case margin throughout. We did not retune
the rule for each fleet size.

.. csv-table:: Table 6. Fleet requirements under alternative replenishment rules
   :header: "Reorder at", "Dispatch", "Trucks", "Lost cases/day", "Wait (min)", "Cost (€/day)"
   :widths: 16 20 13 17 15 19
   :class: input-choices

   3 cases,Reactive,12,55.4,32.9,5545
   3 cases,Reactive,13,43.9,29.4,5651
   3 cases,Buffered,12,27.2,22.8,5120
   3 cases,Buffered,13,16.2,18.5,5231
   5 cases,Reactive,12,19.6,34.5,5200
   5 cases,Reactive,13,13.6,30.3,5355
   5 cases,Buffered,12,9.7,24.7,4977
   5 cases,Buffered,13,4.5,19.8,5148

Under current practice, the extra driver recovered 11.5 cases per day,
worth approximately €138 in contribution. After accounting for changes
in mileage, inventory and waiting penalties, the maximum economic
daily rate for the truck was €208.51 (paired standard error €16.49).
At the quoted rate, daily cost rose by €106.49.

Earlier ordering had a larger effect on availability. With 12 trucks
and reactive dispatch, raising the reorder point from three to five
reduced unmet demand from 55.4 to 19.6 cases per day. Measured waiting
time actually rose by 1.6 minutes. Stores could wait longer and still
serve more customers because they had more stock when the wait began.

The lowest-cost plan among those tested combined the five-case trigger
with buffered dispatch and the existing fleet. Under that plan a
thirteenth truck recovered only 5.2 additional cases per day. Its
break-even rate fell to €144.05 (standard error €9.37). Both rates
include the modeled service penalty. They are conditional on the
operating rules and prices in this case.

Operational recommendation
--------------------------

Defer the €315 hire in the modeled network. First establish which
stores can accept a ten-case delivery with five cases still on hand.
Check shelf and backroom capacity, remaining shelf life and write-offs.
The model charges for inventory but assumes unlimited storage and no
spoilage. These omissions favor earlier orders.

For the empirical review list, run a separate store-level test.
Randomly assign comparable stores to the sales or risk ranking at the
same five-check limit. Record the count discrepancy, action taken,
time to restore availability, labor minutes and write-offs for each
review. Measure the fraction of afternoon hours flagged across **all eligible
store–product pairs**. Measuring only the items selected for review would
confound the quality of the ranking with the effect of intervention.


For the fleet trial, replay the dispatch policies with the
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

If the replay supports a pilot, fix the agreed reorder point and group weeks by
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

The distribution model omits overnight operations, driver breaks and changes in
demand patterns between estimation and evaluation. The estimates
describe the specified network and prices. The field trial would
establish whether those estimates transfer to an operating fleet.

Reproduction and reading
------------------------

The observed results use Dingdong-Inc's
`FreshRetailNet-50K <https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/tree/c374e85975c82816c495acfa904cc55ab14a47d3/data>`_
under `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_.
The review lists and aggregates are our calculations. See the
`dataset paper <https://arxiv.org/abs/2505.16319>`_ for the data
collection method. Download both Parquet files into one directory and run
the :download:`DuckDB query <../../tutorial/stockouts.sql>` there.
The default end hour is 18. Set it to 16 or 20 to reproduce the
shorter and longer windows.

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
