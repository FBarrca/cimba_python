Retail logistics: When should a truck leave?
============================================

You dispatch ten trucks from one depot to keep fifty stores supplied.
The busiest part of the city changes during the day. Sales peak in the
north at 10:00 and in the south at 16:00. A truck that finished a delivery
in the north could spend much of the afternoon driving back south.

How the delivery network works
-------------------------------

1. **Load at the depot.** Each truck starts at block 44 with six totes.
   Each tote holds ten cases. A truck can serve six stores before reloading.
2. **Take a call.** A store requests one tote when stock falls to three
   cases or fewer. Customers keep buying while the truck is on the road.
   Anyone who finds an empty shelf leaves without buying.
3. **Deliver.** Drivers travel north, south, east or west. Each block is
   one kilometer and takes five to seven and a half minutes in traffic.
   Unloading takes five minutes. A driver with totes left can take the
   next call from that store's location.
4. **Reload.** An empty truck returns to the depot. Two trucks can load
   at once. Loading takes ten minutes, and a third truck must wait.

.. figure:: ../static/delivery_map.svg
   :alt: Fifty stores and a depot at 44. From 66, drive east to 67 or south to 76 and west two blocks to 74.
   :width: 100%

   Dots mark stores. The colored lines show two possible routes for one
   idle truck at the afternoon peak. Each gap between intersections is 1 km.

The problem with waiting for a call
-----------------------------------

At 16:00 a loaded truck is idle in block 66. Neither of the two stores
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

If 67 calls while the truck is still in 66, the driver can get there and unload in as little as
ten minutes. For 74 the same job takes at least twenty minutes. Both
stores would have at most three cases left when they call. The farther
store has to make those cases last twice as long in light traffic.

Waiting for calls gives us a baseline. Across 200 simulated weeks,
stores waited **38.4 minutes** on average and **5% of demand went unfilled**.
A lost sale costs €12 per case. Getting a head start might save sales, but
every kilometer costs €0.85 and a truck heading south could be needed east.

**Can we reduce the total daily cost by moving idle trucks before a call?**
We'll keep the ten trucks and the three-case reorder point fixed while we
test this idea. The city, demand and prices are fictional.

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
* **Transition.** Suppose we head for 74. At 16:05 we are in block 76, two blocks
  from 74. We can turn back if 67 calls, but now it is two blocks away instead of one.
* **Objective.** Minimize expected cost over five trading days. We report it per day.

The forecast for 74 could be right and the move could still be costly
if 67 calls first. We need to judge a sequence of decisions over the week.

Which dispatch policies should we test?
---------------------------------------

A **policy** tells the dispatcher what to do in each state. Following
Bit Bros' `The Sequential Decision Toolbelt
<https://bitbros.consulting/insights/sequential-decision-toolbelt/>`_,
we'll compare four policies in the same simulated network.

1. **Wait for calls.** Assign trucks to open requests. Leave other drivers
   where they are. At 16:00 our truck stays in 66.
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

For one idle truck, take the highest positive score. With ten trucks, two
drivers might pick the same store. We use HiGHS to choose the assignments
together. Each idle truck gets at most one store and each store gets at most
one truck. Open calls get 100 extra points so they take priority.

Once assigned to an open call, the driver completes the delivery. For a
predicted call, the driver moves just one block. Five minutes later the
dispatcher checks the shelves again and can change the destination.

Which kind of policy is this?
-----------------------------

This is a **cost function approximation (CFA)** like :doc:`wind_battery`. The
optimizer chooses the current assignment using a score that stands in for its future
consequences. The forecast looks ahead to the next call. The optimizer makes
no assignments for 16:05 or later.

A **direct lookahead** like :doc:`lookahead` would try staying, moving to 67 and
moving to 76. For each choice it would carry the resulting truck position into
future dispatches and compare the accumulated costs. You can use a buffer in
either design. What distinguishes them is what happens to each candidate action
inside the policy.

**Try one step of direct lookahead by hand.** Suppose exactly one store will
call at 16:05, each equally likely. Ignore traffic and count only kilometers
through the delivery. From 66, waiting costs (1 + 3) / 2 = 2 km on average.
Moving to 76 costs 1 + (2 + 2) / 2 = 3 km. Moving to 67 costs
1 + (0 + 4) / 2 = 3 km. Waiting wins because it keeps both options open.
What changes if you also charge for the time the caller waits?

This little calculation uses invented probabilities to show the method.
The dispatcher below uses historical demand and the simpler trip score.

Trust the average day
---------------------

When will a store call? The simplest lookahead takes the average of 60 past days and treats it as
certain. On the average day, the store in block 74 sells two more cases in 20 minutes. That is
four steps, so the trip is worth 0.50 × (20 − 3 − 4) = €6.50.

The store in block 67 sells 2.8 cases in the next half hour. That is just short of three, so a truck
that looks 30 minutes ahead gives it no value at all. Yet it would have called on 31 of the 60 past
days.

The problem is the cutoff. The dispatcher treats 2.8 expected sales just
like zero. If another truck is already covering 74, our truck stays in 66
even though 67 needed it on roughly half the days.

Add a buffer
------------

Try a margin of half a case. At block 67 the forecast stays at 2.8 cases,
but the dispatcher now compares 2.8 + 0.5 = 3.3 with the three cases needed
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
     - €3.38
     - €5.73
     - 74

With three cases of buffer, both stores seem about to call in the next five minutes. Then only the
distance counts, and the truck goes to the store that is less likely to need it. The buffer has erased the timing difference.

Use the odds
------------

For block 74, score the two possible outcomes separately.

* **Call within 30 minutes.** On 52 of 60 days the store would have called.
  On those days the call came after three steps on average, so the mean
  score was €0.50 × (20 − 3 − 3) = €7.00.
* **No call within 30 minutes.** On the other eight days the trip scored
  −€0.85 × 3 = −€2.55.

Weight each score by the fraction of days it occurred. The result is **€5.73**.

.. math::

   \frac{52}{60} \times 7.00 - \frac{8}{60} \times 2.55 \approx 5.73

Here **odds** is the code's label for an empirical probability. For block 67 the probability is
31/60. The mean path predicts no call despite those 31 days.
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
Run each candidate through the same 60 simulated weeks. Each week includes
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
   20 minutes    +277 ± 17    +348 ± 18    +294 ± 20    +175 ± 19     +98 ± 18    +369 ± 18
   30 minutes    +339 ± 17    +382 ± 19    +305 ± 20    +172 ± 19     +70 ± 17    +398 ± 18
   45 minutes    +364 ± 16    +414 ± 13    +303 ± 21    +147 ± 19    +103 ± 17    +400 ± 18

.. figure:: ../static/delivery_buffers.svg
   :alt: Saving by buffer size for three horizons. All three lines peak at half a case and lose most
         of the saving at three cases.
   :width: 100%
   :figclass: forecast-plot

   The same peak at every horizon.

* **Half a case is enough.** It adds €43 to €71 a day, whichever horizon you choose.
* **More is worse.** With three cases, most of the saving is gone. The trucks no longer know which store
  comes first.
* **Horizon and buffer do different jobs.** At block 67, average cumulative
  sales reach 2.78 cases at step six and 3.40 at step seven. Extending the horizon
  from 30 to 45 minutes admits a call at step seven. Adding half a case instead
  admits it at step six. Extending the horizon leaves the time of an already
  visible call unchanged. A buffer can move it earlier. Tune them together.

Test it on new weeks
--------------------

The largest estimated saving was €414 per day. Fix the horizon at 45 minutes
and the buffer at half a case **before** drawing 200 fresh weeks. This
protects the comparison from picking a setting that happened to suit the
tuning weeks. Use 45 minutes for the probability rule too.

.. code-block:: console

   $ uv run --extra highs python -m tutorial.deliveries compare

Fill measures the share of requested cases sold. Early kilometers count
travel before a call and are included in total kilometers. The last column
averages daily cost over each policy's 20 most expensive weeks.

.. code-block:: text

                       Fill  Wait min  Early km    Km  Cost €/day   Saving ± SE  Bad weeks €/day
   Wait for calls     95.0%      38.4         0   584       4,912                          5,284
   Mean forecast      97.1%      28.8       207   647       4,546      +366 ± 9            4,918
   Forecast + buffer  97.2%      27.3       220   638       4,501      +411 ± 9            4,883
   Odds               97.2%      27.8       212   636       4,502      +410 ± 9            4,882

Using the mean forecast saves €366 a day against waiting. To isolate the
buffer's contribution, subtract costs **within each week**, then average
those paired differences. Each ± in the table gives one standard error
against waiting. For the other comparisons, use the corresponding pair.

.. code-block:: python

   from tutorial import deliveries as d

   results = d.compare()
   for other in (1, 3):  # mean forecast, then empirical probabilities
       saving = results.cost.compare(a=2, b=other)
       print(saving.difference, saving.standard_error)

The buffer saves **€44.60 ± €8.38** per day against the mean forecast.
Against empirical probabilities the estimate is **€1.01 ± €8.17**. These
weeks give us little reason to prefer either on cost. They do not establish
that the policies are equivalent.

The buffered rule uses one adjustable number. The probability rule avoids
choosing that number, but still needs a horizon and a scoring rule. Both use the
same 60 historical days. Even the probability rule estimates calls store by store.
It never simulates two stores competing for the same truck at 16:05.

Should stores order earlier or should we add a truck?
-----------------------------------------------------

The operations manager can also change when stores call or hire another
driver and truck. Earlier orders give drivers more time before shelves
empty. Another truck lets them handle more calls at once.

Run each change separately against the plain 45-minute forecast on the
same 100 new weeks. Use the first row of this table as the baseline because
these weeks have different demand from the previous experiment.

.. code-block:: console

   $ uv run --extra highs python -m tutorial.deliveries slack

.. code-block:: text

                       Fill  Wait min  Early km    Km  Cost €/day   Saving ± SE  Bad weeks €/day
   Mean forecast      97.4%      28.2       214   644       4,485                          4,811
   Forecast + buffer  97.5%      26.6       226   631       4,443     +42 ± 11             4,772
   Odds               97.5%      27.4       215   632       4,451     +33 ± 11             4,805
   Call at 5 cases    98.8%      31.2       184   663       4,342    +143 ± 11             4,632
   11 trucks          98.5%      22.4       277   635       4,556     -72 ± 12             4,809

   Extra spending on driving, stock and trucks, and what it saves on service
   Forecast + buffer  spend   -11   save   +31   spends less and saves
   Odds               spend   -10   save   +23   spends less and saves
   Call at 5 cases    spend   +27   save  +169   €6.35 per euro
   11 trucks          spend  +309   save  +237   €0.77 per euro

* **Forecast buffer.** Only the dispatcher changes. Here it drives fewer total
  kilometers despite moving more often before calls.
* **Earlier reorder point.** Stores now place real calls at five cases. This
  changes the stock carried and the work waiting for trucks. Each extra euro
  spent saves €6.35 in waiting and lost sales.
* **Extra capacity.** An eleventh truck expands the set of feasible assignments.
  Each extra euro spent saves €0.77 in waiting and lost sales.

These are separate changes to the same baseline. To find the return on earlier
orders **after** adding a forecast buffer, run those two policies head to head.

What should the dispatcher do?
------------------------------

**With the current fleet and ordering rule**, use the 45-minute forecast
with half a case of buffer. In the 200-week test, that cut average waiting
from 38.4 to 27.3 minutes and saved €411 per day against waiting for calls.
The probability rule is a reasonable alternative at a similar cost.

**If stores can change when they order**, test the five-case trigger next.
It saved €143 per day against the plain forecast even though the average
wait increased. Stores had more stock left while they waited, so fewer
customers left empty-handed. The extra truck delivered the shortest waits
but raised daily cost by about €72.

Before you believe it
---------------------

* **The past looks like the future here.** The 60 days come from the same demand as the test weeks. With
  real data, tune the buffer again when demand changes.
* **The history saw every request.** Sales records hide customers who found an empty shelf.
  :doc:`retail/history` shows what to do about that.
* **We simplified.** Nights are skipped, and drivers take no breaks.
* **The grid is coarse.** We tried half a case and one case, and nothing in between.

**Try it.** Make a lost sale cost €30 instead of €12 by changing ``PER_LOST``, and run ``tune`` again. Does the
best buffer move? What if a kilometer costs €4?

.. admonition:: The idea to keep
   :class: idea-to-keep

   A buffer is a policy parameter. Keep zero in the experiment. Choose the
   setting by what happens after repeated decisions, even if a different
   setting predicts demand more accurately.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 28 72
   :class: input-choices

   * - Word
     - Meaning
   * - Lookahead
     - Here we project calls. A direct lookahead also projects the consequences of candidate actions.
   * - Horizon
     - How far the lookahead sees. Here 20 to 45 minutes.
   * - Buffer
     - Here a margin added once to cumulative forecast sales when predicting a call.
   * - Odds
     - The share of past days on which something would have happened.
   * - Return on slack
     - What a buffer saves for each extra euro it costs.

What you learned
----------------

* Moving idle trucks before stores call saved €366 a day. A small buffer added €45.
* A large buffer makes everything look urgent and throws the saving away.
* The tuned buffer and empirical probabilities gave similar average bills in this test.
* Compare a buffer with other uses of the same money before you buy it.

Where next
----------

:doc:`stress_test` breaks a policy on purpose. :doc:`proving` plans a trial in the real
network. :doc:`../guides/inventory_frontier` puts a price on a service level.
