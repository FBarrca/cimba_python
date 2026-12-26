1. Define the regional replenishment policy
=============================================

A supplier sends parts to the plant. The empty packaging travels back
to the supplier. In the routing files the supplier is therefore a
*customer* of the empty-container depot. The release column counts newly
available empties at the depot. A requirement counts containers needed
at a supplier before the next evening delivery.

We use depot ``90017100`` and packaging type ``SLI---0770``. Among sites
present in all three plans with positive requirements in the first, take
the nearest 35 by road distance, breaking ties by numeric site code.
This makes a geographically compact teaching region. The records do
not establish which depot actually served each supplier.

.. csv-table:: July 15 through August 2, 2021
   :header: Plan issued, Depot releases, Supplier requirements, July 15 releases, July 16 releases

   July 12, 1082, 647, 150, 158
   July 13, 575, 645, 0, 163
   July 14, 552, 661, 90, 0

Under the last plan, even perfectly timed deliveries would leave at
least 109 requirements uncovered over the period. The first 41 occur
before the first delivery. Those 41 contribute to the shortfall and
must not be added to the 109 a second time.

Price a day's routes
--------------------

A vehicle has 13,000 units of loading length. Each container takes 50,
so it can carry 260. Each route starts at the depot and ends at the
last supplier. It can visit up to three suppliers within ten driving
hours. The model allows multiple departures per day, including Sundays.
It has no shared fleet ceiling. Demand for vehicles is an output.

Each departure costs 150, each stop 40 and each kilometre one cost unit.
On July 15, 83 units fit in one truck by volume. Serving 26 separate sites
requires **at least nine routes**. The baseline sends nine at a cost of
4,308. The stop limit drives the number of departures that day.

The baseline starts each route at the nearest unserved destination to
the depot. From there it takes the nearest feasible next stop and
repeats once. The distance and duration matrices come from the July 12
instance. :doc:`solver` measures what this shortcut costs.

.. literalinclude:: ../../../tutorial/renault.py
   :pyobject: routes

Specify the policy
------------------

In sequential decision analytics, a policy maps the state observed at
each review to a feasible action. Write this as :math:`x_t = \pi(S_t)`.
Here :math:`S_t` includes the stock and forecast available on morning
:math:`t`. The output :math:`x_t` is a manifest and its routes. The
object we design, tune and evaluate is :math:`\pi`.

The policy has two parts. The loading rule assigns quantities to suppliers.
The routing rule groups those deliveries into trips. First hold routing
fixed to compare loading rules. Then hold the manifests fixed to measure
the contribution of routing. A forecast supplies information to either
policy. A forecast error matters economically when it changes what the
policy does or what that action costs.

**State.** After morning consumption, observe the date, stock remaining at
each supplier and stock available at the depot. Keep the forecast and dated
storage allowances alongside those physical quantities.

**Action.** Choose integer quantities for the 35 suppliers. Partition the
positive quantities into routes and order the stops on each route.

**New information.** The next morning reveals releases and requirements.
The baseline dispatcher uses the July 12 forecast throughout. Only the
simulator reads later plan values for the day being replayed. This deliberate
delay lets us study what stale information costs. :doc:`forecast` changes
the forecast while keeping the replay fixed.

**Transition.** Each supplier uses available containers first and substitutes
for any shortfall. Deliveries arrive that evening. Tomorrow starts with
tonight's stock. There is no backlog.

**Objective.** Minimize freight plus 201 per substitute and 2,170 per
container above a supplier's allowance each night. The model gives no
terminal credit for remaining stock. These are benchmark cost units.

Where the boundary matters
--------------------------

We give these suppliers first access to the depot's releases. Other lanes
absorb any stock above the depot's nightly allowance of 171 at no cost
to this subset. We omit competition for trucks and packaging, excess
costs at the depot and the movements of loaded parts. We retain July 12
opening stocks, allowances and route data in every replay. These choices
let us attribute differences to changed flows. They preclude extrapolating
the totals to the wider network.

Data and reproduction
---------------------

Louis Bouvier, Guillaume Dalle, Axel Parmentier and Thibaut Vidal (2023),
`Continent-scale inventory routing instances <https://doi.org/10.5281/zenodo.8177237>`_,
`CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_.
We selected 36 sites and one commodity from instances 210712, 210713
and 210714, aligned the dates to the July 12 calendar and converted the
CSV fields to :download:`JSON <../../../tutorial/data/renault/case.json>`.
The depot comes first, then suppliers in increasing distance order. To rebuild the file from the original
archive, run

.. code-block:: bash

   python tutorial/data/renault/extract.py /path/to/instances.tar.gz

Next, :doc:`simulation` turns the morning and evening events into a process.
