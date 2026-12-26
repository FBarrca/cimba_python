Look ahead with a buffer
========================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** An idle truck could leave before a store calls. How sure should you be before
   you send it?

   **You will learn to**

   * score an early trip in euros
   * see what a lookahead misses when it trusts the average day
   * add a buffer to the forecast, and find the size that pays
   * compare a buffer with odds, and with slack in other places

   **Builds on** :doc:`framing`, :doc:`wind_battery` and :doc:`lookahead`.

   **Try it.** :download:`deliveries.ipynb <../../tutorial/deliveries.ipynb>` · :doc:`Setup <notebooks>`

Ten trucks restock fifty stores in a city of 10 by 10 blocks, each a kilometer long. A store calls
when it is down to three cases, and a truck brings it ten. Customers who find an empty shelf leave.

At 16:00 one truck stands idle in block 66. Nobody has called. Two stores might call soon:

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

Should the truck go to one of them, or stay where it is?

What do we decide every five minutes?
-------------------------------------

Use the five parts from :doc:`framing` to follow the truck through one decision.

* **State.** We know the time, stock, open calls, trucks already on the way, and
  the positions and loads of available trucks.
* **Decision.** Commit a truck to a real call, move it one block toward a possible
  call, or leave it in place.
* **New information.** Demand arrives and traffic affects delivery times.
* **Transition.** Suppose we head for 74. At 16:05 we are in block 76, two blocks
  from 74. We can turn back if 67 calls, but now it is two blocks away instead of one.
* **Objective.** Minimize expected cost over five trading days. We report it per day.

That extra block on the way back is why this is a sequential decision. Today's move
changes the cost of the next one.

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

HiGHS then assigns the idle trucks to stores so that the total is as high as possible. Real calls get 100
extra points, so they always go first. A truck that heads for an expected call drives one block and
then decides again.

Which kind of policy is this?
-----------------------------

This is a **cost function approximation (CFA)** like :doc:`wind_battery`. The
optimizer chooses today's assignment using a score that stands in for its future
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

This is the weak spot. In the `Sequential Decision Toolbelt
<https://bitbros.consulting/insights/sequential-decision-toolbelt/>`_ Adam DeJans Jr. says it plainly: a
deterministic lookahead "treats forecasts as certain and does not hedge".

Add a buffer
------------

His first repair is to keep the simple model and tune a buffer. We add some cases to the forecast
once to cumulative demand. For each step up to horizon **H**, ask whether

.. math::

   \text{forecast sales by that step} + b \;\ge\;
   \text{stock now} - \text{reorder point}.

The first crossing gives the predicted call time. The **buffer** *b* changes when
the dispatcher acts. The store still calls at three cases, and the simulator
still draws the same demand. Half a case is a decision threshold. Nobody ships
half a case.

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

That is the case for `probabilistic forecasts
<https://www.lokad.com/probabilistic-forecasting-definition/>`_ that Lokad makes. Costs pile up in the
unusual cases, and an average hides them. In code the difference is small. The average day is one more row in the
table of past days, and the lookahead reads either that row or all the others:

.. literalinclude:: ../../tutorial/deliveries.py
   :pyobject: Deliveries.look_ahead
   :dedent: 4

Tune the buffer
---------------

There are two optimization problems here. **Inside** each decision, choose truck
moves with the highest total score for fixed *H* and *b*. **Outside** the policy,
choose *H* and *b* with the lowest average simulated bill. A bigger buffer can
raise both trip scores and still send the truck the wrong way.

This separation is central to Powell and Ghadimi's
`parametric cost function approximation <https://arxiv.org/abs/2201.00258>`_.
How large should the buffer be? DeJans' advice is to `let a simulator decide
<https://bitbros.consulting/insights/cost-functions-are-policy-knobs/>`_. We simulate five trading days with sales,
traffic, reloading and two loading bays. The bill adds up €0.85 per kilometer, €0.50 for every five minutes that
a call stays open, €12 per lost case, €0.12 a day per case on the shelf and €315 a day per
truck with its driver. The city and its prices are made up.

``tune`` tries every buffer with every horizon on the same 60 weeks:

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

We picked 45 minutes and half a case because they did best in those 60 weeks, so they were partly lucky.
``compare`` tests them on 200 new ones. "Bad weeks" is the mean cost of the most expensive tenth.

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

Is this the best place for slack?
---------------------------------

Joannes Vermorel of Lokad has a sharper question for anyone who adds a buffer. What else could you do
with the same resources? He asks `"What is the rate of return?"
<https://www.lokad.com/tv/2025/11/6/safety-stocks-arent-safe/>`_ ``slack`` compares each option
with the plain forecast, on 100 new weeks.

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

If you chose by waiting time alone, you would buy the truck. That is why Vermorel calls a service level `a
proxy <https://www.lokad.com/tv/2026/2/19/the-hidden-cost-of-service-levels/>`_: it can point the right
way, but it doesn't know what things cost.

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
