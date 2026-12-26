Write the transition as a PyCimba model
========================================

The SDA transition :math:`S_{t+1} = S^M(S_t, x_t, W_{t+1})` describes
how the state moves forward. In PyCimba it is a process that reads like
the dispatcher's week. Observe the orders leaving now, apply the policy,
record the cost and wait six hours for the next departure.

The network
-----------

Five stores and a depot come from the ``abs1n5`` inventory routing
benchmark of Archetti et al., hosted by
`Leandro Coelho <https://www.leandro-coelho.com/instances/inventory-routing/>`_.
The coordinates set the geometry and relative store sizes. The daily
demand means come from Table 1 of the paper. Monday to Saturday splits
into twelve six-hour slots. Stores travel alone or in pairs, and a
delivery covers demand until the next visit, which must come within
three slots. The :download:`order generator <../../../tutorial/albert_heijn_data.py>`
draws hourly orders with a shared daily shock.

The model
---------

.. literalinclude:: ../../../tutorial/albert_heijn.py
   :pyobject: Distribution

Each SDA element has a clear place in the model.

* **State** is the local data: ``remaining`` standby trips, the current
  period and the longest overflows seen at this departure.
* **Exogenous information** arrives through ``cb.Input`` fields. The
  model calls ``orders.next()`` only when a route departs, so it cannot
  look ahead.
* **The policy is data.** The ``threshold`` input supplies the minimum
  tour length for spending standby. A greedy rule, a tuned CFA and a
  lookahead differ only in the values bound to it.
* **The transition** is the loop body, ending in ``cb.hold`` to advance
  the clock.
* **The objective** is recorded per week in ``cb.Dataset`` fields, ready
  for paired comparisons.

Bind inputs, not code
---------------------

.. literalinclude:: ../../../tutorial/albert_heijn.py
   :pyobject: simulate

A timetable becomes three traces: departures per slot, order volumes per
route and tour lengths. Training, validation, test and stress weeks use
the same model class. Only the traces change, so comparing policies
requires no change to the process or recompilation. Because every policy
sees the same store-hour orders, differences between policies are paired.

The model compiles once in about 1.7 seconds. Then it replays 3,000
weeks, or 36,000 dispatch decisions, in about 25 milliseconds on a
laptop. That speed lets the next page tune parameters on validation
weeks and still check the winners on thousands of fresh ones.

**Follow one transition.** A route of length 34 overflows now. A route of
length 698 may overflow later. Using standby now saves 17 and spends it.
Waiting saves 349 if the long route spills, so waiting pays when that
chance exceeds 17/349, about 4.9%. :doc:`policies` turns this trade-off
into rules.
