Find the decisions before choosing a model
============================================

Suppose a dispatcher says, “We keep hiring extra trucks on Friday.”
Before fitting a forecast, ask four questions. What can we change?
When must we commit? What do we know then? What consequence matters?

This is the starting point of
`Warren Powell's Sequential Decision Analytics and Modeling <https://bookstore.emerald.com/sequential-decision-analytics-and-modeling-hb.html>`_
and the :doc:`PyCimba framing tutorial <../../tutorial/framing>`.
The same physical event can lead to several different decision problems.

Work backwards from Friday
--------------------------

The orders are 18 and 12 containers. One vehicle holds 26.
The missing four places are a consequence of earlier decisions.
Use the following map to match each decision to its information.
Section numbers refer to the
`paper <https://pubsonline.informs.org/doi/epdf/10.1287/opre.1040.0150>`_.

.. list-table::
   :header-rows: 1
   :widths: 23 37 40

   * - Decision maker
     - Decision and timing
     - Information then available
   * - Network planner (section 3)
     - When revising the week, which stores form a permanent group?
     - Store locations, restrictions and travel costs.
   * - Replenishment planner (section 3)
     - At what times should the group receive deliveries? How long may it wait?
     - Hourly demand forecasts, receiving windows and maximum delivery gap.
   * - Load planner (section 3)
     - For each interval, how many trucks go direct or shared? How much goes on each?
     - Volume by store until the following visit and vehicle capacities.
   * - Planner managing uncertainty (section 5)
     - How much space should remain free in planned trucks?
     - Forecast errors and the cost of handling overflow.
   * - Fleet scheduler (section 5)
     - Which truck type and vehicle should cover each route today?
     - Route durations, leased fleet, driver limits and feasible start times.
   * - Depot supervisor (section 5)
     - Which departures can move by 15 minutes to smooth loading?
     - Loading profile, travel delays and remaining appointment slack.
   * - Dispatcher (sections 1 and 5)
     - When orders arrive, what additional trips must leave?
     - Actual order quantities and available vehicles.

The teaching model adds one contract decision. Before a week begins,
how many discounted extra trips should we reserve? This creates a
scarce resource whose use today changes tomorrow's choices. The paper
models fleet assignment in greater detail and does not specify this
contract.

Frame the linked decisions
--------------------------

At the planning review, the state contains the network, operating
constraints and a history of store orders. An action fixes the groups
and timetable. A separate purchasing decision fixes the number of
reserved trips. These commitments become part of the dispatcher's
state. Forecasting produces information for those decisions. A forecast
does not assign a truck.

At a departure, let :math:`r` be the remaining reservation count and
:math:`m` the number of overflow trips. Choose :math:`u` reservations
to spend, with :math:`0 \le u \le \min(r,m)`. Hire the other
:math:`m-u` trips. The next state has :math:`r-u` reservations, the
same timetable and newly revealed orders. Unused reservations expire
at the end of the week.

The objective is to minimize expected weekly cost of planned trips,
reservation fees and extra trips while shipping every order. A shorter
route may increase total cost if it leaves too little room for a busy
day. A cheap standby contract may be wasted if the schedule already
has ample space.

Which policy belongs where?
----------------------------

.. list-table::
   :header-rows: 1

   * - Powell policy class
     - Decision in this series
   * - Policy function approximation (PFA)
     - Use a reserved trip at the first opportunity. This simple rule
       maps the current state directly to an action.
   * - Cost function approximation (CFA)
     - Change the truck capacity available to the planning optimizer
       with a tunable buffer, or penalize spending a reservation.
   * - Direct lookahead (DLA)
     - Compare using standby now with rolling out later departures on
       historical weeks.
   * - Value function approximation (VFA)
     - Estimate what one additional reservation will be worth after
       this departure, given how many remain.

The shipment and fleet labs isolate decisions from the paper. They
hold other choices fixed to expose the trade-offs. The final experiment
combines weekly planning, reservation quantity and dispatch. Its cost
excludes the separate fleet lab's lease and workload scores.

**Before continuing**, write down the earliest decision you would
change to prevent the Friday overflow. Which decisions are still
available after the two stores have placed their orders? Follow the
clock in :doc:`simulation`.
