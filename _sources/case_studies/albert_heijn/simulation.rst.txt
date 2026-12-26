Model the transition with discrete events
===================================================

The objective is to minimize **expected weekly transport cost** while
serving every order and meeting the maximum gap between deliveries.
Start with two decision times. Later we vary the reservation quantity.

At a planning review, choose the store groups and their recurring
delivery slots using only historical demand and network data. The
group's next visit determines how much the current visit must cover.
Commit to the resulting timetable for the evaluation period.

At dispatch, observe the orders for the routes leaving now. If a truck
overflows, hire extra capacity. For a second experiment, suppose the
depot also has **one standby trip per week** at the regular rate.
Should the dispatcher use it now or save it for a longer trip?

The standby allowance is an extension for teaching sequential decisions.
The paper describes additional shipments, fleet assignment and workload
balancing. It does not specify this allowance or the rates below.

State, action and information
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - SDA element
     - At departure slot t
   * - State
     - The committed timetable, slot, observed orders on departing
       routes and whether the standby trip remains available.
   * - Action
     - Hire all extra trips or assign the standby trip to one overflow.
       All planned trucks leave. All orders ship.
   * - New information
     - The next slot's store orders become known at its dispatch event.
       The policy never inspects later orders in the evaluation week.
   * - Transition
     - Consume the standby allowance if used, advance six trading hours,
       reveal the next orders and reset the allowance at the weekly boundary.
   * - Contribution
     - Each regular or standby trip costs its tour length. Each hired
       extra trip costs 1.5 times that length. The multiplier is assumed.

An overflow of 27 units on a 26-unit truck needs one extra trip.
An order of 53 needs two. When several routes overflow together, use
standby on the longest eligible tour if using it at all. That maximizes
the immediate saving and leaves the same state for the next slot.

The transition function is a discrete-event simulation
------------------------------------------------------

In the notation of :doc:`the SDA framework <../../tutorial/framing>`,
the transition :math:`S_{t+1}=S^M(S_t,x_t,W_{t+1})` is implemented by
the PyCimba process below. A policy supplies a minimum tour length for
using standby. The process observes the current orders, applies that
rule, records the cost and yields the clock to the next dispatch.

.. literalinclude:: ../../../tutorial/albert_heijn.py
   :pyobject: Distribution

The simulation samples complete order scenarios before execution.
``replay`` aggregates the store-hour volumes covered by each delivery
and binds the resulting order totals to ``cb.inputs.trace``. A total
represents an order already submitted by the store. The underlying
hourly counts are a way to generate consistent orders across schedules,
not point-of-sale data available in advance. No store inventory is
carried between visits because each order covers its entire interval
and overflow is always delivered.

Each replication is one independent cyclic week. A Saturday order
covering Monday uses the Monday hours of that same scenario. This
convention preserves every store-hour exactly once, including at the
boundary. It does not model a chronological sequence of weeks with
trends. The policy cannot consult the scenario to infer a later order.

**Follow one transition.** A short route of length 34 overflows now.
A longer route of length 698 might overflow later. Using standby now
saves 17 and leaves no allowance. Waiting saves 349 if the longer
route spills and zero otherwise. With only these two opportunities,
waiting is attractive above a probability of 17/349, about 4.9%.

Start with the allowance disabled to isolate the timetable decision.
Then hold the chosen timetable fixed and vary the dispatch policy.
Check the available data in :doc:`evidence` before fitting a forecast.
