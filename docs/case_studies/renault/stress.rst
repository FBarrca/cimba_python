7. What would justify a field trial?
====================================

The July 14 plan schedules 90 containers for Thursday, July 15. Friday's
morning requirement is 80. If the depot releases Thursday's batch one
day late, no vehicle can deliver it before Friday's shift. Because the
suppliers start empty, even a policy with a large reserve will need 80
substitutes on Friday. The reserve helps only where the depot had time
and stock to build it.

Test a specific disruption
--------------------------

Suppose each of the six planned batches independently has a 10% chance
of arriving one day late. This is a sensitivity assumption. The three planning records
cannot tell us the frequency of delays. A delayed batch is available the
next morning even if that day's new batch is itself delayed.

.. literalinclude:: ../../../tutorial/renault_stress.py
   :pyobject: Delayed

Keep the July 14 flows and the July 12 forecast. Compare the rule selected
in :doc:`search` with the one-day baseline. Draw once per date, even on
days when nothing is released. This keeps the disruptions identical even
when the two rules dispatch on different dates.

.. literalinclude:: ../../../tutorial/renault_stress.py
   :pyobject: paired

.. code-block:: python

   from tutorial.renault_stress import paired

   results = paired(0.1)
   change = results.cost.compare(a=0, b=1)
   print(change.difference, change.confidence_interval())

To check the pairing, capture the daily quantities in a small run. The two
policies must see identical releases in each trial. The trial index changes
the release schedule, while the policy index changes only the decision.

.. code-block:: python

   import numpy as np

   audit = paired(0.1, replications=10, record=True)
   for trial in range(10):
       baseline = audit.arrivals.trial(0, trial)[1]
       selected = audit.arrivals.trial(1, trial)[1]
       np.testing.assert_array_equal(baseline, selected)
       assert baseline.sum() == 552

.. csv-table:: Mean cost over 2,000 paired replications per assumption
   :header: Delay chance, One day, Four days, Four minus one, 95% interval

   0%, 78006, 92057, +14051, fixed
   10%, 79623, 92659, +13037, "12876 to 13197"
   25%, 81612, 94142, +12530, "12319 to 12740"

Run ``uv run --extra stats python -m tutorial.renault_stress`` to reproduce
the table. Columns are rounded independently. The interval measures Monte
Carlo error in the mean difference under the stated delay model. Even 2,000
runs tell us nothing about how often the July 14 revision resembles actual
withdrawals.

Which policy merits a field trial?
----------------------------------

**Keep the four-day rule out of live dispatch for now.** It costs less
than the baseline on the two plans used for selection. It costs more on
the third, even when a quarter of batches are assumed to arrive late.
The comparison is against a simulated one-day rule. We have no measurements
of the incumbent policy.

A shadow trial can resolve two practical questions without changing any
shipments. Do the two suppliers identified in :doc:`search` incur the
assumed overflow cost? Can they accept earlier deliveries on the proposed
dates?

At each cutoff, save the forecast version, actual release time, available
stock, suggested load, accepted manifest and reason for any override.
Confirm weekend receiving hours before scoring a Sunday route. Collect
actual withdrawals, substitutes and nightly overflow by supplier.
A simulated inventory ledger must follow each alternative separately
once the manifests diverge.

Before starting, agree on the maximum acceptable substitutions at each
supplier and the actual cost of overflow. Compare complete operating
periods with independent starting inventories or carry stock forward
between consecutive periods. Reject any policy that breaches a supplier
commitment. If the remaining policies reduce cost across fresh periods,
the next step is a limited live trial with the depot and suppliers.
