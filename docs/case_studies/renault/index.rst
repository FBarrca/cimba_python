Returning reusable packaging at Renault
=======================================

A plant releases 116 empty containers for this region this morning. One supplier is
28 km away, another is 54 km away. A truck could visit both before tonight.
Should the dispatcher send it, wait for a larger load, or buy substitute
packaging when the suppliers run short?

Parts travel from suppliers to assembly plants. Once the parts are unpacked,
the empty packaging travels **back to suppliers** so they can send more parts.
In this direction the plant is a depot and the parts supplier is a customer.
The central dispatcher controls departures, stop order and quantities. The
plant releases empties and suppliers consume them according to production
needs outside the dispatcher's control.

The deliverable is a **policy** that can answer the question every morning
as conditions change. We will build it for one real regional network and
test it with synthetic requests. The dispatches and performance estimates
are teaching results. They describe no observed Renault operations.

The simulation opens with each site's published ``initial_inventory``
(the column of the same name in ``per_commodity.csv``), exactly as the
original benchmark and its reference implementation do. In this region
that column is zero everywhere. :doc:`opening` asks what changes if the
network was already running, as a labelled sensitivity scenario.

**For a workshop**, start with :doc:`week`: one simulated week as an event
log and a timeline, in plain language.

.. toctree::
   :maxdepth: 1

   week
   transition
   policies
   evidence
   service
   opening

:download:`Run the case notebook <../../../tutorial/renault.ipynb>`
in a source checkout. It reconstructs a decision, runs the parameter search
and compares the selected policies.

Choosing a regional network
---------------------------

Bouvier, Dalle, Parmentier and Vidal describe a continent-wide problem in
`Solving a Continent-Scale Inventory Routing Problem at Renault
<https://arxiv.org/pdf/2209.00412>`_ (§§1–2, 7.1, 8 and Appendix C).
The paper solves planning instances using flow relaxations, packing and
large neighborhood search. Its authors mention additional treatment of
noisy forecasts in production. They do not specify a production forecasting
rule that we could replay.

The authors' `71 instances <https://zenodo.org/records/8177237>`_ include
overlapping calendars. Treat the six-digit directory names as planning
vintages in YYMMDD order. Snapshot **210526** has 18 depots, 613 supplier
codes, 30 packaging types and 21 service dates from 27 May to 16 June 2021.
We chose this snapshot for its full three weeks, earlier fitting data and
active release schedule.

#. Pick depot **90016100** in northern France and type **BAC-O-6423**.
   This pair has a dense catchment and substantial releases.
#. Sum each supplier's ``demand.csv`` row for that type across the original
   calendar. Of 613 codes, 238 have a positive sum. This is the definition
   of active, fixed before generating requests.
#. Sort by outbound kilometres in ``distances.csv``, then numeric code.
   Keep the first 35, at 24–187 km. Retain distinct codes even where
   coordinates coincide. Join by code throughout, since row order can change.

.. figure:: network.png
   :alt: Northern France supplier coordinates with a short two-stop route east of the depot and a longer route south then north.
   :width: 100%

   Coordinates come from each site's global.csv. Lines connect stops in
   sequence. The distance and duration matrices supply the road metrics.
   Some supplier symbols overlap.

The solid route visits 26610800 then 22040200. Its 28 + 34 km cost
€150 for a truck, €80 for two stops and €62 for distance, **€292** in
all. Separate direct trips cost €218 + €244 = €462. Both drops take
effect tonight. On the dashed route to 22102700 then 40741601, 4 + 6
hours reaches the daily driving limit exactly. The second drop becomes
available tomorrow evening. The detour takes 430 km versus 331 km for two direct trips.
One fewer truck still saves €51 (€660 versus €711). Four extra substitutes
at €16 each would erase that saving.

What the extract preserves
--------------------------

The snapshot plans 1,286 units of supplier requirements and 1,471 depot
releases. All 36 opening stocks are zero. The files assign no releases to
a region. In the full instance, which the reference implementation reads
whole, 14 depots release this type and any of them may serve any of the
238 active suppliers. Network-wide, 10,529 units are released against
10,587 required, a ratio of 0.9945. We give the region the same ratio: it
receives 0.9945 × 1,286 / 1,471 = **86.94%** of each day's depot release,
rounded down daily, or 1,274 units over 21 days. Giving the region the
whole stream would oversupply it by 14% and turn storage into the largest
cost. :doc:`evidence` also tests 85% and 70% of this share.

* The truck holds floor(13,000 / 84) = **154 units** using the common
  length scale in ``general_constants.csv`` and ``commodity_lengths.csv``.
  We need no assumption about the physical unit of length.
* We interpret cost units as euros following the paper's Figure 8.
  The directed matrices give km and hours. Each substitute costs €16.
  Each unit above the nightly free limit costs €85 at the depot or €170
  at a supplier, every night. The depot's free limit is 211 units.
  The site files ``per_commodity.csv`` and ``maximum_stock.csv`` give
  these rates, initial stocks and dated limits.
* Routes may make up to **three stops**, the ``S_max = 3`` that
  InventoryRoutingLNS.jl fixes in its reader (the files do not state it).
  The simulator keeps the reference timing, including next-day arrivals;
  the policies search only same-evening deliveries.
* There is no model here for the inbound parts network, plant turnaround
  or other regions.

Differences from the reference implementation
---------------------------------------------

We read and interpret every file as `InventoryRoutingLNS.jl
<https://github.com/LouisBouvier/InventoryRoutingLNS.jl>`_ does: per-site
``initial_inventory``, excess and shortage rates from ``per_commodity.csv``
by column name; daily ``release.csv``, ``demand.csv`` and
``maximum_stock.csv`` on one calendar (the extractor checks the dates);
directed distances without a return leg; and arrival on day
``t + floor(hours / 10)``. Three differences are deliberate.

* **Demand is a plan, not a known future.** The reference code solves each
  snapshot offline with ``demand.csv`` as certain demand. We treat it as
  the issued plan, perturb it with historical revisions, and let a policy
  decide each morning from what it has seen. That is the sequential
  decision problem this case studies; its costs are not comparable to the
  paper's offline solutions.
* **One depot and one packaging type.** The reference model routes 30
  types from all depots at once. Here a truck carries only BAC-O-6423, so
  it never shares capacity or stop costs with other types. Freight per unit
  is likely overstated relative to a mixed load.
* **A regional release share.** In place of competition among depots for
  suppliers, the region receives the instance-wide release-to-demand ratio
  described above.

The bundled extract adapts *Continent-scale inventory routing instances*,
Louis Bouvier, Guillaume Dalle, Axel Parmentier and Thibaut Vidal (2023),
`DOI 10.5281/zenodo.8177237 <https://doi.org/10.5281/zenodo.8177237>`_,
under `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_.
It subsets sites and matrices and aggregates earlier revisions.
:download:`Source and rebuild instructions <../../../tutorial/renault/SOURCE.md>`
include the archive checksum.

Next, :doc:`transition` specifies what the dispatcher sees before committing
a truck.
