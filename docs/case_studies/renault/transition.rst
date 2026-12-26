From daily decisions to a discrete-event model
===============================================

Sequential decision analytics starts with the information available at
the instant of choice. A truck sent today changes tomorrow's options.
A substitute bought this morning is already a sunk cost.

The decision problem
--------------------

**State.** At the decision epoch on day *t*, keep available depot stock,
supplier stocks after morning use, shipments indexed by future receipt
evening, and requests observed through this morning. The calendar, original
plan, allocation factor, release schedule, capacities, rates, routes and
fitted coefficients are fixed inputs. The forecast needs only today's
deviation from plan, but the history also supports an audit.

**Action.** Choose zero or more open truck routes. A manifest row
``(i, a, j, b, k, c)`` drops *a* units at supplier *i*, then *b* at *j*
and *c* at *k*, all distinct. At most three stops are allowed, as in the
reference implementation. Use ``(-1, 0)`` for each absent later stop.
Each actual drop is a positive integer. Loads cannot exceed 154 per truck or collectively
exceed available depot stock. Every stop must arrive within the calendar.
The fleet is unlimited and no return arc is charged.

**Exogenous information.** The next morning brings the next vector of
synthetic requests. Releases follow the fixed plan times the known allocation
factor, rounded down daily. The policy sees neither future shocks nor future
requests. The order of posting both morning events before dispatch is a
teaching assumption consistent with the paper's morning and evening balances.

**Objective.** A policy maps that state to a manifest. Choose its parameters
to minimize expected cost over whole 21-day trajectories. For each day add
freight, €16 times missing units, and each site's excess rate times units
above its evening limit. Include the final night. There is no terminal stock
credit or service constraint. Report the fraction of requests filled with
reusable stock separately, since cheap substitution may lower service.

The simulation clock
--------------------

The `paper <https://arxiv.org/pdf/2209.00412>`_ gives the route clock in
equations (3)–(5) and inventory balances in (6). We model them as a
discrete-event simulation. Each actor is a PyCimba process that waits until
its own time of day with ``cb.hold`` and then changes the shared state:
depot and supplier stock, plus the dispatcher's ledger of units on trucks.
Every route is a ``Truck`` model spawned by the dispatcher, which drives to
its stops and unloads at each one when it gets there.

.. list-table::
   :header-rows: 1
   :widths: 13 17 70

   * - Time
     - Process
     - What happens
   * - 06:00
     - ``depot``
     - The plant posts the region's share of today's empties.
   * - 06:00
     - ``suppliers``
     - Today's requests arrive. Each supplier uses stock it held last night.
       Missing units are bought as substitutes immediately: no backlog, and
       substitutes never become reusable stock.
   * - 07:00
     - ``dispatcher``
     - The policy gets a snapshot of the state and returns a manifest. The
       whole manifest is validated, the depot is debited, and one ``Truck``
       is spawned per route.
   * - 08:00–18:00
     - ``Truck``
     - The truck leaves at 08:00 and drives at most 10 hours a day, resting
       overnight. At each stop it unloads into that supplier's stock.
   * - 22:00
     - ``night``
     - Units above each site's limit are charged. Units on hand and on
       trucks are counted.

The times only fix the order of events; the costs do not depend on the clock
hours. A drop reached after *h* hours of cumulative driving lands on day
departure + floor(*h* / 10), the reference rule, between 08:00 and 18:00.
It is always after that morning's use, so even a one-hour trip serves
requests only from the next morning. An invalid manifest ends the trajectory
with infinite cost.

:download:`model.py <../../../tutorial/renault/model.py>` holds the
processes and :download:`transition.py <../../../tutorial/renault/transition.py>`
the rules they apply, each written once: ``serve`` (use stock, substitute
the rest), ``freight`` (validate and price a manifest), ``schedule`` (enter
each drop under its arrival day), ``arrival_day`` and ``storage``. A process
copies the live state, applies a rule and writes it back. A lookahead policy cannot run the simulation
inside its own decision, so :doc:`policies` uses ``step``, the same rules
aggregated to one day: tonight's manifest and night close, then tomorrow
morning. A test replays every recorded manifest through ``step`` and
reproduces the simulated cost and closing stock exactly. Another checks that
each truck unloads at the time and place its route implies.

Check a transition by hand
--------------------------

Suppose the first morning follows the original plan exactly. With zero
opening stock all 83 units need substitutes (€1,328). The depot releases
134, of which the region's share is floor(0.8694 × 134) = 116. Send 20
units to 26610800 and 10 to 22040200 on the solid route.
Immediately after booking there are 86 at the depot and 30 in transit.
At night the suppliers hold 20 and 10, below their limits of 51 and 43.
The day's cost is €1,620. Tomorrow's planned requests of four and five
would leave 16 and five before any new arrivals.

.. code-block:: python

   import numpy as np
   from tutorial.renault.data import INITIAL, N, T
   from tutorial.renault.transition import book, receive

   stock = INITIAL.copy()
   stock[N] += 116
   due = np.zeros(T * N, dtype=np.int64)
   assert book(0, stock, due, np.array([[2, 20, 4, 10, -1, 0]])) == (292, 2)
   assert stock[N] == 86 and due.sum() == 30
   receive(0, stock, due)
   assert (stock[2], stock[4], due.sum()) == (20, 10, 0)

An invariant holds at every close. Total reusable units on hand and in
transit equal opening units plus cumulative releases less requests actually
served from reusable inventory. Neither dispatch nor receipt creates stock.
Check this before comparing policies. A system that lets tonight's arrivals
cover this morning's use would overstate service even with perfect forecasts.

Next, :doc:`policies` turns these states and actions into five rules.
