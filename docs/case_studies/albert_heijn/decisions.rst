Find the decisions
==================

Before forecasting anything, ask what we can change, when we must
commit, what we know at that moment and which consequence matters. This
is the first step in
`Warren Powell's sequential decision analytics <https://bookstore.emerald.com/sequential-decision-analytics-and-modeling-hb.html>`_
and the :doc:`framing tutorial <../../tutorial/framing>`.

Work backwards from Friday's extra truck. Section numbers refer to the
`paper <https://pubsonline.informs.org/doi/epdf/10.1287/opre.1040.0150>`_.

.. list-table::
   :header-rows: 1
   :widths: 22 40 38

   * - Decision maker
     - Decision and when
     - Information available then
   * - Network planner (§3)
     - Every few months: which stores share a truck?
     - Locations, travel costs, store restrictions.
   * - Replenishment planner (§3)
     - Same review: when does each group receive deliveries?
     - Hourly demand forecasts and the maximum gap between visits.
   * - Load planner (§5)
     - Same review: how much space to leave free on each truck?
     - Forecast errors and the cost of an extra trip.
   * - Dispatcher (§1, §5)
     - At each departure: hire a truck or use a reserved standby trip?
     - Today's actual orders and the standby trips still available.

The first three commit to a **repeating weekly timetable**. The
dispatcher works inside it, one departure at a time. The standby trip is
our teaching addition. It creates a scarce resource, so using it now
changes later choices. The paper describes extra shipments but no
standby contract.

The five SDA elements
---------------------

**State.** The committed timetable, the current departure slot, the
orders on routes leaving now and whether the standby trip remains.

**Decision.** At the planning review, choose groups, visit times and
spare capacity. At each departure, use standby on one overflow or hire
every extra truck. Every order ships.

**Exogenous information.** Store orders, revealed only when their route
departs. A policy never sees later orders in the same week.

**Transition.** Consume standby if used, advance six trading hours and
reveal the next orders. The standby allowance resets at the end of the
week.

**Objective.** Minimize expected weekly cost. Regular trips cost their
tour length. Extra trips cost 1.5 times as much, an assumed premium.

Which policy class fits where?
------------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Powell class
     - Policy in this case
   * - Policy function approximation (PFA)
     - Deliver every morning (fixed times). Use standby on the first overflow.
   * - Cost function approximation (CFA)
     - Plan with a capacity buffer of z standard deviations. Use standby
       only when it saves more than a tuned threshold.
   * - Direct lookahead (DLA)
     - Price extra trips on training scenarios inside the weekly route
       optimization. Compare using standby now with rolling out the rest of
       the week.

A forecast informs these policies, but makes no decisions itself.
:doc:`simulation` turns the five elements into code.
