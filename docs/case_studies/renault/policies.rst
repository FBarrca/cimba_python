Designing a reusable dispatch policy
====================================

A dispatcher needs two decisions. How much stock would justify a visit?
If a visit is worthwhile, which stops should share a truck? We keep the
same route builder across all five policies so we can inspect where the
decisions differ.

A five-day rule and its buffered variant
----------------------------------------

For each supplier sum the next five days of the issued plan, stopping at
the calendar boundary. Add *b* times its mean daily plan over the original
21 days. Round up, cap at tonight's free limit and subtract current stock
and any receipts due tonight. Keep only positive deficits. On the final
day we drop the buffer and send nothing.

The **baseline** sets *b* to zero. The **cost function approximation
(CFA)** treats each unit below this buffered target as a €16 liability.
This changes which trips pay for themselves. The buffer is measured in
days of average requirements, with no change to physical capacity or the
simulator's invoices.

.. math::

   G(r) = 16 q_r + 85 \min(q_r, [D-211]^+) -
          (150 + 40 s_r + k_r)

Here *D* is depot stock remaining, and a candidate serves *q* units of
outstanding deficits at *s* stops over *k* km. The middle term values the
depot excess avoided tonight. The builder evaluates direct trips and both
orders of all distinct pairs that arrive this evening. Fill the first
deficit then the second subject to stock and truck capacity. Choose the
largest strictly positive gain. If that truck has room, append the third
stop with the largest positive marginal gain that still arrives tonight.
Update stock, remove visited suppliers and repeat. Stop when no candidate
pays. Ties follow array order.

This greedy search permits one visit per supplier per day. It never
reorders a chosen pair to fit a third stop, so it can miss a better
combination of routes. Enumerating this small neighborhood
keeps thousands of forecasts and decisions cheap enough for a notebook.
There is no claim of an exact vehicle-routing solution.

For example, consider 13 units needed at site 26610800 and no depot
excess. Avoiding €208 of deficit fails to justify a €218 direct trip.
The site's original plan is 120 units. A quarter-day buffer adds
0.25 × 120 / 21 units before rounding, raising the target to 15.
With zero stock the €240 benefit now covers the trip. The real cost
depends on whether those units are used.

Learning from revised plans
---------------------------

The files supply successive plans. For type BAC-O-6423 take adjacent
vintages within each time partition. Match supplier codes within 200 km
of the depot in both vintages and intersect service dates. For a common
date let *x* be the older plan, *y* the newer one and *e* the newer minus
older plan on the preceding common date. Require both dates and both
vintages to be in the partition. Pooling near the depot gives more
examples than restricting history to the 35 selected codes.

For example, the 29 January and 2 February snapshots both plan one unit
for supplier 26610800 on 4 February. For 5 February the requirement falls
from five units to three. This contributes one row with *x* = 5, *e* = 0
and *y* = 3. It says nothing about how many containers were consumed.

We fit a linear model without intercept by least squares on 24,011 rows
before 1 April 2021. Identical triples are weighted by their frequency.
The fitted conditional prediction in units is

.. math::

   \hat y = \max(0,\ 0.918515 x - 0.152638 e).

On 23,230 later rows from 1 April through 25 May, leaving the plan unchanged
gives mean absolute error **0.192** and root mean squared error **1.149**.
With the lag set to zero the fitted model scores **0.218** and **1.126**.
With the preceding revision supplied it scores **0.225** and **1.126**. It reduces
large squared errors a little at the cost of worse absolute error.

This check asks how well the next service date can be predicted **given
the preceding date's revision**. That revision belongs to the newer file
and would be unknown when the older file was issued. It is a proxy for
a daily observation. Only the unchanged and zero-lag variants use
information available at the earlier issue time. Adjacent windows overlap
and the target itself is a plan. There are no verified consumption labels.

In the simulation the dispatcher observes today's actual synthetic request.
Subtract today's original plan to initialize *e*. Predict tomorrow, replace
*e* by tomorrow's prediction minus its plan, and recurse. Tomorrow morning
discard that projection and update with the new observation. Coefficients
stay fixed. For example, if today's request exceeds plan by two and
tomorrow's plan is four, the prediction is about **3.37 units**.

Building test paths separately
------------------------------

For each supplier-day sample one training revision *y − x* from the group
with original plan zero, 1–4, 5–9 or at least 10. Add it to the issued
quantity and clip at zero. PyCimba draws one standard normal per cell in
fixed order. Its normal CDF selects an empirical quantile, so all policies
see the same requests on a matched path, even if a policy does nothing.

This generator and the predictor use the same historical partition but
different rules. Errors are independent across suppliers and dates.
Even a planned zero can become positive (270 of 19,616 zero-plan training
examples). The model may invent weekend activity and misses correlated
shutdowns, release errors and changes in revision behavior with lead time.
A new random seed cannot correct those limitations.

Rolling out alternative decisions
---------------------------------

**Direct lookahead (DLA)** uses the fitted forecast and no buffer. The
**combined policy** adds the CFA buffer in both the first and subsequent
route builds. Each morning they perform the following search.

#. Generate five candidate manifests. Try waiting and using 1, 3, 5 or
   10 days of forecast cover. These are quantities to propose, distinct
   from the number of days used to evaluate a proposal.
#. Copy the state for each candidate. Charge freight and tonight's
   excess, then serve the next morning's rounded forecast and charge
   substitutes. On later days add the allocated release and use the
   five-day builder as a continuation rule. Forecasts stay fixed inside
   this calculation.
#. Score three or six such nights and following mornings, ending no later
   than the last morning. Select the least expensive candidate, keeping
   the first on ties. Commit only today's manifest.

The rollout calls ``transition.step``, the simulation's rules aggregated to
one day, with rounded forecasts in place of requests, so the plan is scored
with the same rules as the outcome. It starts from tonight's position with nothing
else in transit, which is exact because the builder only creates
same-evening drops. It omits costs after its last projected morning,
including final-night storage when it reaches the boundary. The **outer
experiment** charges every night. Supplier limits can fall after dispatch,
so today’s cap does not guarantee zero future supplier excess.

Planning over sampled futures
-----------------------------

The **sampled lookahead** keeps the same five candidates and the same
buffer, but replaces the single rounded forecast with *K* imagined request
paths. Each request over the rollout horizon is the forecast plus a normal
error, rounded and clipped at zero. The error's standard deviation depends
on the plan size (0, 1–4, 5–9 or at least 10 units) and is estimated from
the fitted forecast's residuals on the training revisions. The planner
draws these errors from its own input, ``imagined``, so its sampling never
shifts the simulator's request shocks. Every candidate is scored on the
same *K* futures using ``transition.step``, and the lowest average wins.
With zero noise the rule reduces exactly to the combined policy.

Read :download:`data.py <../../../tutorial/renault/data.py>` for the fit
and :download:`policy.py <../../../tutorial/renault/policy.py>` for
``build``, ``rollout``, ``dispatch`` and ``sampled``. The two-coefficient forecast
runs directly inside the compiled policy. Next, :doc:`evidence` selects
the buffer and horizon on complete simulated trajectories.
