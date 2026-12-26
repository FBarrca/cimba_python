5. Which deliveries can wait?
=============================

The dispatcher can consolidate shipments by sending several days of
requirements at once. That saves money only if later routes actually
disappear or become cheaper. Loading extra containers can also leave a
supplier above a storage limit next week.

A **rollout** estimates both effects. Compare alternative dispatches from
the same morning stock. For each alternative, simulate what happens
afterwards under one common **continuation policy**. Here that policy
delivers tomorrow's requirements each evening, with no reserve. Comparing
the resulting costs isolates the effect of today's decision.

Construct the alternatives
---------------------------

Choosing zero through five days of cover independently at 35 suppliers
would give :math:`6^{35}` combinations before checking feasibility. Restrict
the choice to six network decisions. Either wait or apply a common cover
target of one to five days. The allocation rule from :doc:`simulation`
converts each target into quantities. Distinct targets can yield the same
manifest when supply runs out or the extra days have zero demand.

.. literalinclude:: ../../../tutorial/renault_lookahead.py
   :pyobject: choose

**Cover** controls which quantities the dispatcher considers today.
The **evaluation horizon** controls how long to follow their consequences.
For every candidate, project inventories and routes through August 2.
Charge today's freight and overnight excess plus all future freight,
substitutes and excess. Exclude shortages incurred this morning because
the dispatcher can no longer prevent them.

.. literalinclude:: ../../../tutorial/renault_lookahead.py
   :pyobject: score

The arrays ``have`` and ``send`` keep simulated decisions separate from live
stock. The calculation uses July 12 projections for future releases.
Supplier requirements come from the forecast passed to ``score``.
The helpers use Numba's ``register_jitable`` so the same functions work
in Python for inspection and inside a compiled PyCimba model.

Price a dispatch
----------------

Take July 15 under the original plan. All 35 suppliers started empty,
so the 38 substitutes already used cost 38 × 201 = 7,638 under every
action. The depot has just released 150 containers. The following code
shows how much leaves today, how many routes it takes and the total cost
from now through August 2 under each option.

.. code-block:: python

   import numpy as np
   from tutorial.renault import FLOWS, N, manifest, routes
   from tutorial.renault_lookahead import score

   stock = np.zeros(N, dtype=int)
   stock[0] = FLOWS[0, 0, 0]
   forecast = FLOWS[0].ravel()
   load = np.zeros(N, dtype=int)
   for days in range(6):
       if days:
           manifest(0, stock, forecast, days, 0, load)
       trips, freight = routes(load)
       print(days, load.sum(), trips, freight, score(0, stock, load, forecast))

.. csv-table:: Projected cost from dispatch on July 15 through August 2
   :header: Cover, Units sent, Trips today, Freight today, Remaining cost

   Wait, 0, 0, 0, 50063
   1 to 3 days, 83, 9, 4308, 37688
   4 days, 147, 9, 4308, 34432
   5 days, 150, 9, 4308, 34243

The one-day and five-day manifests serve the same 26 suppliers today.
The difference appears on **Sunday, July 18**. With the larger opening
delivery, only 15 containers still need to go out on Sunday, down from 79.
Nine routes become two and freight falls from 4,099 to 843. On Monday,
eight routes still run but they cost 189 less. Together these changes
explain the projected saving of 3,445.

Return to the opening question with **90 containers available**. Set
``stock[0] = 90``, clear the load and repeat the comparison above. The
rollout sends all 90. Bringing seven units forward costs no extra freight
today and reduces projected cost from 37,688 to 37,575. The margin is
only 113, less than the cost of one substitute. That small advantage
depends on how well the July 12 schedule anticipates the next releases.

Reconsider the decision tomorrow
--------------------------------

.. literalinclude:: ../../../tutorial/renault_lookahead.py
   :pyobject: Rollout

The subclass replaces the dispatch decision. It inherits the morning
consumption, route pricing and overnight accounting from ``Packaging``.
Only today's winning quantities leave the depot. Tomorrow the dispatcher
observes fresh stock and ranks the alternatives again.

.. code-block:: bash

   uv run python -m tutorial.renault_lookahead

.. csv-table:: Full replay costs, including the opening shortages
   :header: Scenario, One day, Three days, Rollout

   July 12, 45326, 32611, 26798
   July 13, 93611, 79172, 95134
   July 14, 78006, 75076, 112759

Why does the first row differ from the projection? With five days of cover
today followed by one-day dispatch forever, the cost would be
34,243 + 7,638 = 41,881. Replanning every day reduces it to 26,798.
Whenever the original plan holds, the dispatcher can always choose the
one-day continuation again, so each new comparison can only maintain
or reduce the projected cost.

That argument depends on the forecast. In the July 14 replay, rollout saves
five trips and 12 substitutes relative to three-day cover. Freight falls by
1,135 and shortages by 2,412. But 19 additional container-nights above the
allowance cost 41,230. The result is a **37,683 increase** in total cost.

Use the fitted forecast inside the rollout
-------------------------------------------

Feed the forecasts from :doc:`forecast` to both the candidate loads and
the continuation rule. Keep future releases at their July 12 projections
so that only supplier requirements change.

.. code-block:: python

   from tutorial.renault_forecast import fit, simulate

   replay = simulate(fit(), rollout=True, record=True)
   print(replay.cost.values.ravel())

.. csv-table:: July 14 replay with two dispatch policies
   :header: Requirement forecast, Three-day cover, Rollout

   July 12, 75076, 112759
   July 13, 51600, 47550
   Regression, 51600, 47550

Trace the change to supplier **28610400**. On July 22 the rollout using
the older plan sends nine containers and closes with nine. With the revised
plan it sends six and closes with seven. The supplier uses five on July 23.
When its allowance falls to two on July 24, the two policies hold four and
two respectively. The older forecast leaves this supplier over the limit
for 19 container-nights across the replay. That one site accounts for
41,230 of the 65,100 excess charge.

To reproduce that inventory check, use the per-supplier observations
captured during each trial. The observations exclude the depot, which
explains the one-row offset in the limits.

.. code-block:: python

   from tutorial.renault import DATA, DAYS, LIMIT

   site = DATA["suppliers"].index("28610400")
   for method in (0, 1):
       _, observations = replay.closing.trial(method, 0)
       stock = observations.reshape(DAYS, -1)[:, site]
       excess = np.maximum(0, stock - LIMIT[site + 1])
       print(stock[7:10], excess.sum())  # July 22–24 and full-period excess

The ranking reverses when the forecast changes. With July 13 requirements,
rollout costs 4,050 less than three-day cover. The fitted forecast produces
the same dispatch cost here. Evaluate the forecast and dispatch rule
together before choosing either.

Next, :doc:`search` tests whether choosing a fixed rule across two
revisions protects against a third.
