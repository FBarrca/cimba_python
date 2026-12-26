A week in the network
=====================

This page is for planners, dispatchers and managers. It shows what the
simulation does in one week, in the order things happen, before any
statistics. Two ways of dispatching face exactly the same requests from the
35 suppliers:

* **React when short.** Send a truck when a supplier will run out within
  five days and the trip pays for itself.
* **Plan ahead with a buffer.** Keep about three days of extra stock at each
  supplier, and test several plans against a forecast of the next six days
  before choosing one.

A day in the network
--------------------

* **06:00.** The plant releases empty containers to the depot. Each supplier
  uses the containers it had last night. If it is short, it buys substitute
  packaging for €16 a container.
* **07:00.** The dispatcher looks at stock everywhere and decides which
  trucks to send. A truck carries up to 154 containers and visits at most
  three suppliers.
* **08:00 to 18:00.** Trucks drive up to 10 hours a day and unload at each
  supplier when they arrive. Containers delivered today are used from
  tomorrow morning.
* **22:00.** Stock is counted. Each container above a site's limit costs
  €85 a night at the depot and €170 at a supplier.

The first morning
-----------------

The published data starts every site empty, so on Thursday 27 May the
suppliers are short of 74 containers and buy €1,184 of substitutes. The
depot receives 116. Under *plan ahead with a buffer* the event log reads:

.. list-table::
   :header-rows: 1
   :widths: 8 14 52 12 10

   * - Time
     - Who
     - What
     - Containers
     - Euros
   * - 06:00
     - Depot
     - receives empty containers from the plant
     - 116
     -
   * - 06:00
     - Suppliers
     - 16 sites short, substitutes bought
     - 74
     - 1,184
   * - 07:00
     - Dispatcher
     - books truck 1: 21 to 26610800, then 25 to 2573222, then 23 to 2573223
     - 69
     - 522
   * - 07:00
     - Dispatcher
     - books truck 2: 17 to 22040200, then 19 to 7908419, then 8 to 7204704
     - 44
     - 487
   * - 09:00
     - Truck 1
     - unloads at supplier 26610800 (28 km)
     - 21
     -
   * - 10:00
     - Truck 2
     - unloads at supplier 22040200 (54 km)
     - 17
     -
   * - …
     - …
     - four more drops between 12:00 and 15:00
     - 75
     -
   * - 22:00
     - Night count
     - on hand: depot 3, suppliers 113
     - 116
     -

*React when short* sends one truck that morning, with 108 containers to three
suppliers, and keeps eight at the depot.

The whole week
--------------

.. figure:: week.png
   :alt: Two timelines for the first week. Trucks run on Thursday and from Monday to Wednesday; no requests arrive at the weekend. Under react when short, depot stock climbs to about 210 by Wednesday; under plan ahead with a buffer it stays low while supplier stock rises.
   :width: 100%

   Top of each pair: one bar per truck, from departure to its last drop,
   with a tick at each unload. Bottom: containers at the depot and at all
   suppliers together, and the containers short each morning.

In this first week the two approaches miss almost the same number of
containers, 243 and 237. Planning ahead sends 555 containers on nine trucks
against 391 on seven, so it pays about €600 more freight. The difference
shows on Wednesday night: reacting when short leaves 208 containers at the
depot, right at its limit of 211, while planning ahead has moved them out to
the suppliers. Over the full three weeks of this same path the depot overflows
under *react when short*, and the totals are €179,811 against €25,735. The
:doc:`evidence` chapter checks this on 96 paths.

One simulated week is a story, not a forecast. Requests here are synthetic,
built from how Renault's published plans used to change, and the results
describe no actual Renault operation.

Use it in a workshop
--------------------

Run section 9 of the :download:`notebook <../../../tutorial/renault.ipynb>`
or, from a source checkout:

.. code-block:: bash

   uv run --extra plot python -m tutorial.renault.workshop

.. code-block:: python

   from tutorial.renault.workshop import POLICIES, event_log, run, save_csv, timeline

   rows, _ = run(POLICIES["React when short"], seed=103)
   save_csv(event_log(rows, detail=True), "react_week.csv")  # every supplier, for a spreadsheet

Change the seed for a different week of requests, or a policy setting such as
``buffer`` to test an idea from the room. Every container and euro in the log
adds up to the simulation's own totals; a test checks this.
