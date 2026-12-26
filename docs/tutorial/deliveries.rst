Retail logistics: When should a truck leave?
============================================

A distributor supplies chilled drinks to 64 convenience stores. Twelve
trucks share a depot on the north bank. Morning sales peak around the
offices of North Market at 10:00. By 16:00 the busiest stores are across
the river, in the residential districts of Old Town and Southbank.

The dispatcher sees stock levels every five minutes. Should an idle
driver head toward a store before it places an order?

How the delivery network works
-------------------------------

1. **Load at the depot.** Each truck leaves block 44 with 60 cases
   packed in six lots of ten. Each delivery takes one lot.
2. **Take a call.** A store requests ten cases when stock falls to three
   cases or fewer. Customers keep buying while the truck is on the road.
   Anyone who finds an empty shelf leaves without buying.
3. **Deliver.** Drivers travel north, south, east or west. Each block is
   one kilometer and takes five to seven and a half minutes in traffic.
   Unloading takes five minutes. A driver with stock left can take the
   next call from that store's location.
4. **Reload.** An empty truck returns to the depot. Two trucks can load
   at once. Loading takes ten minutes, and a third truck must wait.

.. figure:: ../static/delivery_map.svg
   :alt: 64 stores and a depot at 44. From 66, drive east to 67 or south to 76 and west two blocks to 74.
   :width: 100%

   Dots mark stores. The two colored routes start at block 66. In this
   fictional city, the model counts only the main streets, spaced 1 km
   apart. Each north–south avenue crosses the river.

The problem with waiting for a call
-----------------------------------

At 16:10 a loaded truck is idle in block 66. Neither of the two stores
highlighted on the map has called. Which one is at greater risk?

.. list-table::
   :header-rows: 1
   :widths: 28 24 24 24
   :class: input-choices

   * - Store
     - Distance
     - On the shelf
     - Calls after selling
   * - Block 67
     - 1 km
     - 6 cases
     - 3 more cases
   * - Block 74
     - 3 km
     - 5 cases
     - 2 more cases

From 66, a driver can reach 67 and unload in as little as ten minutes. For 74 the same job takes at least twenty minutes. Both
stores would have at most three cases left when they call. The farther
store has to make those cases last twice as long in light traffic.

Waiting for calls gives us a baseline. Across 100 simulated weeks,
stores waited **33.3 minutes** on average and **3.6% of demand went unfilled**.
A lost sale costs €12 per case. Getting a head start might save sales, but
every kilometer costs €0.85 and a truck heading south could be needed east.

**Can we reduce the total daily cost by moving idle trucks before a call?**
We'll keep the 12 trucks and the three-case reorder point fixed while we
test this idea. Demand and costs are illustrative.

Frame the problem with sequential decision analytics (SDA)
----------------------------------------------------------

Every five minutes we face the same choice with different information.
Use the five parts from :doc:`framing` to describe the problem before
choosing a dispatch rule.

* **State.** We know the time, stock, open calls, trucks already on the way, and
  the positions and loads of available trucks.
* **Decision.** Commit a truck to a real call, move it one block toward a possible
  call, or leave it in place.
* **New information.** Demand arrives and traffic affects delivery times.
* **Transition.** Suppose we head for 74. At 16:15 we are in block 76, two blocks
  from 74. We can turn back if 67 calls, but now it is two blocks away instead of one.
* **Objective.** Minimize expected cost over five trading days. We report it per day.

Which dispatch policies should we test?
---------------------------------------

A **policy** tells the dispatcher what to do in each state. Following
Bit Bros' `The Sequential Decision Toolbelt
<https://bitbros.consulting/insights/sequential-decision-toolbelt/>`_,
we'll compare four policies in the same simulated network.

1. **Wait for calls.** Assign trucks to open requests. Leave other drivers
   where they are. At 16:10 our truck stays in 66.
2. **Use the mean forecast.** Estimate when each store will reach three
   cases using average sales for this time of day.
3. **Add a forecast buffer.** Allow for demand arriving sooner by adding
   a margin to predicted sales. Tune that margin in simulation.
4. **Use call probabilities.** Check each historical day separately and
   weigh the benefit of moving against the risk of a wasted trip.

The last three policies use the same assignment method. They differ in
how they predict a call. We'll first work through a **30-minute horizon**,
then test whether a shorter or longer horizon costs less.

.. admonition:: Run the case
   :class: chapter-goals

   Open :download:`deliveries.ipynb <../../tutorial/deliveries.ipynb>`
   (:doc:`setup <notebooks>`) or download the
   :download:`simulation and experiments <../../tutorial/deliveries.py>`.

What is an early trip worth?
----------------------------

An open call costs €0.50 for every five minutes that the store waits. Driving a block takes at least
five minutes and costs €0.85. Staying put scores zero. For an early trip we use two
rough estimates.

* **Call within the horizon.** Score €0.50 × (20 − kilometers − steps until the call).
  We count one step per block and discount later calls because we can reconsider.
  The 20 is a reference distance beyond the longest trip in the city.
* **No call within the horizon.** Score −€0.85 per kilometer for a wasted trip.

These scores rank moves. For instance, the score charges the whole distance for a
wasted trip even though the truck can turn after one block. The simulator charges
the distance actually driven and counts lost sales too.

.. literalinclude:: ../../tutorial/deliveries.py
   :pyobject: Deliveries.worth
   :dedent: 4

For one idle truck, take the highest positive score. With 12 trucks, two
drivers might pick the same store. We use HiGHS to choose the assignments
together. Each idle truck gets at most one store and each store gets at most
one truck. Open calls get 100 extra points so they take priority.

An open call commits the driver to that delivery. An early move commits
the driver for just five minutes. We assume an idle truck can cover one
block in that time. Only deliveries and depot returns face traffic delays.

Which kind of policy is this?
-----------------------------

This is a **cost function approximation (CFA)** like :doc:`wind_battery`. The
optimizer chooses the current assignment using a score that stands in for its future
consequences. The forecast looks ahead to the next call. The optimizer makes
no assignments for 16:15 or later.

A **direct lookahead** like :doc:`lookahead` would try staying, moving to 67 and
moving to 76. For each choice it would carry the resulting truck position into
future dispatches and compare the accumulated costs. You can use a buffer in
either design. What distinguishes them is what happens to each candidate action
inside the policy.

**Try one step of direct lookahead by hand.** Suppose exactly one store will
call at 16:15, each equally likely. Ignore traffic and count only kilometers
through the delivery. From 66, waiting costs (1 + 3) / 2 = 2 km on average.
Moving to 76 costs 1 + (2 + 2) / 2 = 3 km. Moving to 67 costs
1 + (0 + 4) / 2 = 3 km. Waiting wins because it keeps both options open.
What changes if you also charge for the time the caller waits?

Now drop the equal-probability assumption. What does the sales history
say about these two stores?

Predict calls from average demand
---------------------------------

When will a store call? The simplest lookahead takes the average of 60 past days and treats it as
certain. On the average day, the store in block 74 sells two more cases in 20 minutes. That is
four steps, so the trip is worth 0.50 × (20 − 3 − 4) = €6.50.

The store in block 67 sells 2.55 cases in the next half hour. That is just short of three, so a truck
that looks 30 minutes ahead gives it no value at all. Yet it would have called on 28 of the 60 past
days.

The problem is the cutoff. For this decision, 2.55 expected sales have
the same effect as zero. If another truck is already covering 74, our truck stays in 66
even though 67 needed it on roughly half the days.

Add a buffer
------------

Try a margin of half a case. At block 67 the forecast stays at 2.55 cases,
but the dispatcher now compares 2.55 + 0.5 = 3.05 with the three cases needed
to trigger a call. That puts 67 on the list.

To predict *when* the call will come, check each five-minute step up to
the **horizon** *H*. Add the **buffer** *b* once to the cumulative sales
forecast at each check.

.. math::

   \text{forecast sales by that step} + b \;\ge\;
   \text{stock now} - \text{reorder point}.

The first step that satisfies the inequality gives the predicted call time.
The store still calls at three cases. Changing *b* affects where the driver
goes while waiting for that call. It leaves actual stock and demand alone.

.. literalinclude:: ../../tutorial/deliveries.py
   :pyobject: Deliveries.steps_to_call
   :dedent: 4

With half a case of buffer, block 67 reaches three cases after six steps and is worth €6.50. The truck
still goes to block 74, now worth €7.00. But if block 74 were taken care of, it would no longer stand
still.

What would three cases of buffer do? Think about it before you look at the table.

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22
   :class: input-choices

   * - Lookahead, 30 minutes
     - Block 67
     - Block 74
     - The truck goes to
   * - Average day
     - skipped
     - €6.50
     - 74
   * - Half a case of buffer
     - €6.50
     - €7.00
     - 74
   * - Three cases of buffer
     - €9.00
     - €8.00
     - 67
   * - Odds
     - €2.92
     - €6.15
     - 74

With three cases of buffer, both stores seem about to call in the next five minutes. Then only the
distance counts, and the truck goes to the store that is less likely to need it. The buffer has erased the timing difference.

Use the odds
------------

At 74 a call would have come within half an hour on 55 of 60 days.

* **55 calls.** The times to call add up to 171 five-minute steps. The
  average among calls is 171/55 steps, or about 15.5 minutes. The average
  score on these days is €0.50 × (20 − 3 − 171/55), about €6.95.
* **Five days without a call.** The driver risks wasting three kilometers,
  scored at −€0.85 × 3 = −€2.55 each time.

Weight the two outcomes by how often they occurred.

.. math::

   \frac{55}{60} \times 6.9455 - \frac{5}{60} \times 2.55 \approx 6.15

Here **odds** is the code's label for an empirical probability. For block 67 the probability is
28/60. The mean path predicts no call despite those 28 days.
Testing each day first keeps them in the score.

We can test both rules with the same code. The last row of the demand
table holds the average day. For the buffered rule, read that row and add
the margin. For the probability rule, read the 60 individual days with
zero margin and count how often each store calls within the horizon.

.. literalinclude:: ../../tutorial/deliveries.py
   :pyobject: Deliveries.look_ahead
   :dedent: 4

Tune the buffer
---------------

There are two optimization problems here. **Inside** each decision, choose truck
moves with the highest total score for fixed *H* and *b*. **Outside** the policy,
choose *H* and *b* with the lowest average simulated bill. A bigger buffer can
raise both trip scores and still send the truck the wrong way.

We follow the tuning method in Bit Bros'
`Cost Functions Are Policy Knobs
<https://bitbros.consulting/insights/cost-functions-are-policy-knobs/>`_.
Run each candidate through the same 30 simulated weeks. Each week includes
five trading days of demand, traffic and deliveries. After six deliveries
a truck returns to the depot and may have to wait for one of two loading bays.

The weekly bill includes €0.85 per kilometer, €0.50 per five minutes of
waiting per open call, €12 per lost case, €0.12 per case on the shelf per
day and €315 per truck and driver per day. Divide by five to compare daily
costs. Keep the waiting policy as the baseline throughout the experiment.

.. code-block:: console

   $ uv run --extra highs python -m tutorial.deliveries tune

.. code-block:: text

   Saving in €/day against waiting for calls
   Look ahead    buffer 0.0   buffer 0.5   buffer 1.0   buffer 2.0   buffer 3.0   odds
   20 minutes    +327 ± 18    +375 ± 22    +330 ± 24    +170 ± 23    +105 ± 21    +379 ± 23
   30 minutes    +382 ± 23    +405 ± 20    +314 ± 20    +181 ± 21     +99 ± 21    +407 ± 23
   45 minutes    +349 ± 21    +419 ± 20    +312 ± 22    +166 ± 18    +113 ± 18    +402 ± 24

.. figure:: ../static/delivery_buffers.svg
   :alt: Saving by buffer size for three horizons. All three lines peak at half a case and lose most
         of the saving at three cases.
   :width: 100%
   :figclass: forecast-plot

   Each line holds the horizon fixed. Read along it to see the effect
   of changing only the buffer.

**Why tune both?** At block 67, average cumulative sales reach 2.55 cases
at step six and 3.07 at step seven. Extending the horizon from 30 to 45
minutes admits a call at step seven. Adding half a case instead admits
it at step six. A buffer can also bring forward a call already in view.

Half a case gave the lowest average cost at all three horizons. At 45
minutes it added €70 a day to the saving from the mean forecast. Raising
the buffer to three cases cut the saving from €419 to €113. Too many
stores looked equally urgent, just as 67 and 74 did at 16:10.

Test it on new weeks
--------------------

The 30- and 45-minute results are close. We take the best observed
combination, 45 minutes and half a case, and freeze it before testing
on 100 fresh weeks. All three predictive rules get the same 45 minutes.

.. code-block:: console

   $ uv run --extra highs python -m tutorial.deliveries compare

Fill measures the share of requested cases sold. Early kilometers count
travel before a call and are included in total kilometers. The last column
averages daily cost over each policy's 10 most expensive weeks.

.. code-block:: text

                       Fill  Wait min  Early km    Km  Cost €/day   Saving ± SE  Bad weeks €/day
   Wait for calls     96.4%      33.3         0   637       5,601                          5,992
   Mean forecast      97.9%      25.1       251   724       5,255     +346 ± 10            5,640
   Forecast + buffer  98.1%      23.5       265   706       5,187     +414 ± 11            5,561
   Odds               98.1%      24.1       256   707       5,200     +401 ± 12            5,586

Using the mean forecast saves €346 a day against waiting. To isolate the
buffer's contribution, subtract costs **within each week**, then average
those paired differences. Each ± in the table gives one standard error
against waiting. For the other comparisons, use the corresponding pair.

.. code-block:: python

   from tutorial import deliveries as d

   results = d.compare()
   for other in (1, 3):  # mean forecast, then empirical probabilities
       saving = results.cost.compare(a=2, b=other)
       print(saving.difference, saving.standard_error)

The buffer saves **€67.96 ± €8.80** per day against the mean forecast.
Against empirical probabilities the estimate is **€12.28 ± €10.74**. These
weeks give us little reason to prefer either on cost. They do not establish
that the policies are equivalent.

The buffered rule uses one adjustable number. The probability rule avoids
choosing that number, but still needs a horizon and a scoring rule. Both use the
same 60 historical days. Even the probability rule estimates calls store by store.
It never simulates two stores competing for the same truck at 16:15.

Should stores order earlier or should we add a truck?
-----------------------------------------------------

The operations manager can also change when stores call or hire another
driver and truck. Earlier orders give drivers more time before shelves
empty. Another truck lets them handle more calls at once.

Run each change separately against the plain 45-minute forecast on the
same 50 new weeks. Use the first row of this table as the baseline because
these weeks have different demand from the previous experiment.

.. code-block:: console

   $ uv run --extra highs python -m tutorial.deliveries slack

.. code-block:: text

                       Fill  Wait min  Early km    Km  Cost €/day   Saving ± SE  Bad weeks €/day
   Mean forecast      98.2%      24.4       259   717       5,174                          5,490
   Forecast + buffer  98.4%      22.6       275   696       5,100      +73 ± 14            5,383
   Odds               98.3%      23.4       263   700       5,118      +55 ± 11            5,412
   Call at 5 cases    99.3%      26.3       236   738       5,027     +146 ± 16            5,236
   13 trucks          99.0%      20.3       321   712       5,279     -105 ± 15            5,495

   Extra spending on driving, stock and trucks, and what it saves on service
   Forecast + buffer  spend   -17   save   +56   spends less and saves
   Odds               spend   -15   save   +41   spends less and saves
   Call at 5 cases    spend   +32   save  +178   €5.57 per euro
   13 trucks          spend  +312   save  +207   €0.66 per euro

What should the dispatcher do?
------------------------------

**With the current fleet and ordering rule**, use the 45-minute forecast
with half a case of buffer. In the 100-week test, that cut average waiting
from 33.3 to 23.5 minutes and saved €414 per day against waiting for calls.
The buffered trucks drove 69 extra kilometers a day. That cost about €59,
already included in the bill. The reduction in lost sales and waiting
more than paid for the extra driving.

**If stores can change when they order**, test the five-case trigger next.
It saved €146 per day against the plain forecast even though the average
wait rose from 24.4 to 26.3 minutes. Stores had more stock left while they waited, so fewer
customers left empty-handed. The thirteenth truck delivered the shortest waits
but raised daily cost by about €105.

What would change in a real trial?
----------------------------------

The simulated history records every request, even when shelves are empty.
A sales register misses those customers. Use :doc:`retail/history` to
estimate lost demand before fitting a rule to store records.

The model skips nights and driver breaks. Demand follows the same pattern
in the historical and test weeks. Before a pilot, replay actual travel
times and shift schedules, especially on the river crossings.

**Try it.** Increase ``PER_LOST`` from €12 to €30 and rerun ``tune``.
Does the best buffer change? Restore the original price, raise ``PER_KM``
to €4 and repeat.
