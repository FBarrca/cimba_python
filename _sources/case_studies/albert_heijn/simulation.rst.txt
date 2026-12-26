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

One replication is one week. The process walks through the twelve
departures, and the experiment repeats it for as many weeks as we ask.

.. literalinclude:: ../../../tutorial/albert_heijn.py
   :pyobject: Week

Each SDA element has a clear place in the model.

* **State** is the local data: ``remaining`` standby trips, the current
  period and the longest overflows at this departure.
* **Exogenous information** is ``orders``, an ``IndexedInput`` holding
  the week's 60 store-slot orders. A route reads only the slots it
  covers, when it departs.
* **The policy is data.** The timetable arrives as five traces: departures
  per slot, the route's stores, its span and its length. The dispatch
  rule arrives as a ``threshold`` trace. A trace replays from the start in
  every replication, so the same plan runs each week.
* **The transition** is the loop body, ending in ``cb.hold`` to advance
  the clock six hours.
* **The objective** is the week's ``cost``, an ``Output`` with one value
  per replication.

One experiment, every policy, the same weeks
--------------------------------------------

.. literalinclude:: ../../../tutorial/albert_heijn.py
   :pyobject: evaluate

Three PyCimba features do the work.

* **Generated weeks.** ``cb.inputs.generated`` calls the
  :download:`order model <../../../tutorial/albert_heijn_data.py>`
  with a seeded random generator for each replication, so every
  replication is a fresh week. To replay a recorded week instead, bind
  ``cb.inputs.trace`` to the same field. The model stays the same.
* **Policies as design points.** ``cb.sweeps`` links the six policy
  traces, the standby count and the fee into one design axis. One
  experiment runs every policy.
* **Common random numbers.** By default, replication *r* receives the
  same orders at every design point. Each difference between policies is
  paired on the same week, so a few thousand weeks give tight intervals.

The model compiles once in about 1.5 seconds. After that, three policies
on 3,000 paired weeks take about a quarter of a second. Every experiment
on the next page, 219,000 simulated weeks in all, runs in under ten
seconds.

**Follow one transition.** A route of length 34 overflows now. A route of
length 698 may overflow later. Using standby now saves 17 and spends it.
Waiting saves 349 if the long route spills, so waiting pays when that
chance exceeds 17/349, about 4.9%. :doc:`policies` turns this trade-off
into rules.
