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
equations (3)–(5) and inventory balances in (6). All of the physics lives
in :download:`transition.py <../../../tutorial/renault/transition.py>`:
four phase functions, ``morning``, ``book``, ``receive`` and ``storage``,
and their composition ``step``, which maps the state, tonight's manifest
and tomorrow's requests to the next state and the day's cost.

In :download:`model.py <../../../tutorial/renault/model.py>` one PyCimba
process calls the phases at their event times, advancing between them with
``cb.hold``, and adds only the exogenous draws and the bookkeeping. The
lookahead in :doc:`policies` calls the same functions on a private copy.
A test replays every recorded manifest through ``step`` alone and
reproduces the simulated cost and closing stock exactly. The offsets in
days encode precedence, independent of the driving-hours calculation.

.. list-table::
   :header-rows: 1
   :widths: 15 23 62

   * - Offset
     - Event
     - State change
   * - 0
     - Release and use
     - Add releases. Serve requests from previous evening stock. Buy missing units immediately. No backlog or reusable stock comes from substitutes.
   * - 0.125
     - Dispatch
     - Pass copies to the policy. Validate the whole manifest, debit the depot and schedule each drop.
   * - 0.750
     - Receipt
     - Move only today's due quantities from transit into supplier stock.
   * - 0.875
     - Night close
     - Charge excess and record system stock including goods in transit.

For each stop add floor(cumulative driving hours / 10) to the departure
day. A one-hour trip still arrives **after** morning use. An invalid manifest
leaves both ledgers unchanged and makes the trajectory cost infinite.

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
