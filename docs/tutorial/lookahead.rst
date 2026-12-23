21. Plan ahead with simulated futures
=====================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** Can a policy try out its options before it chooses?

   **You will learn to**

   * simulate the coming weeks inside each decision
   * see why one average future gives fragile plans
   * choose between a safety margin and many random futures

   **Builds on** :doc:`forecast_policy` and :doc:`wind_battery`.

   **Try it.** :download:`lookahead.ipynb <../../tutorial/lookahead.ipynb>` · :doc:`Setup <notebooks>`

So far the bottling line has followed a rule. It looks at the stock and makes
the drink that will run out first. It never asks what happens to the other four
drinks in the meantime.

A planner would. In this chapter the policy imagines the coming three weeks for
every choice it has, and takes the cheapest. We do it three times:

* With **one average future**, the plant costs €1,036 a week *more* than with
  the rule.
* With one average future and a tuned **safety stock** (extra stock, in case demand is
  higher than expected), it costs €264 a week less.
* With **100 random futures**, it costs **€990 a week less**.

The options are the same each time. What differs is how the plan deals with
uncertainty.

The script is :download:`tutorial/bottling_lookahead.py <../../tutorial/bottling_lookahead.py>`.
It runs in about two minutes and needs the ``sklearn`` and ``optimize`` extras.

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.bottling_lookahead

What the planner chooses
------------------------

The planner works at the end of a run, or every six hours while the line is
idle. It has 16 options: wait, or make one of five drinks in a short, normal or
long run. A normal run is the one ``MostUrgent`` would make.

For each option it asks: *if I do this now and follow the simple rule
afterwards, what will the next 21 days cost?* Those 21 days are the **horizon**: how far
ahead it looks.

.. figure:: ../static/rollout.svg
   :alt: From the current state two options branch off. Each is followed through nine
         imagined futures. The option with the lower average cost is chosen.
   :width: 100%
   :figclass: forecast-plot

   The idea, drawn for two of the 16 options. The lines are only an illustration.

The rule keeps the question small. We don't have to search every possible
schedule for three weeks. We only choose the next run, and the rule we already
trust fills in the rest. When that run ends, the planner starts again with the
real stock. Methods like this are called *rollouts*, and they belong to the
**look-ahead** group of :doc:`sequential_decisions`.

Imagine one future
------------------

Each imagined future needs a small, fast copy of the plant. It leaves out single
orders and random line stops, and moves about a day at a time:

.. literalinclude:: ../../tutorial/bottling_lookahead.py
   :pyobject: pass_time

.. literalinclude:: ../../tutorial/bottling_lookahead.py
   :pyobject: imagine

These are plain functions compiled with Numba, so a model can call them and you
can also test them from Python. Do test them. In our first version the new
pallets arrived *before* the changeover. The planner then believed that
switching to an empty drink cost no sales, and it switched far too often.
A test now checks that case.

Plan inside the policy
----------------------

The plant doesn't change. ``RunPolicy`` is a ``Policy`` that starts the cheapest
option and finishes that run. It leaves the costs to its subclasses.

.. literalinclude:: ../../tutorial/bottling_lookahead.py
   :pyobject: RunPolicy

``PlanAhead`` fills in the costs by imagining futures.

.. literalinclude:: ../../tutorial/bottling_lookahead.py
   :pyobject: PlanAhead

Three details matter:

* **Every option faces the same futures.** ``draw_future`` runs before the loop
  over options. An option can't win because it was given easier weeks. It's the
  same idea as comparing policies on the same quarters.
* **Imagined demand has its own input.** ``surprise`` is separate from the
  inputs that drive the real orders, so the planner can't peek at them.
* **It finishes what it starts.** ``tanks_left`` keeps the line on the planned
  run. When we let the planner change its mind after every tank, it kept
  finding small imagined gains and paid €800 for each switch.

``inflate``, ``safety``, ``low_stock`` and ``caution`` are switched off at first.
We'll need them when we add a safety margin.

``draw_future`` starts from the forecast of :doc:`forecast_policy` for the first
week and from mean demand after that. Then it moves demand up or down at
random. ``spread`` sets how far, and is close to how much the plant's weekly
demand really varies.

One average future
------------------

First we set ``spread`` to 0 and ``futures`` to 1. The planner gets the best
forecast we have, and believes it completely. We compare it with the tuned rule
on 500 quarters that weren't used to tune anything.

.. code-block:: text

                          Stock Changes  Lost Cost/week 95th pct vs rule           95% CI
   Rule                     753     2.8  40.5    12,360   20,385
   Rule and forecast        686     3.0  41.4    12,186   20,442    -174      -258 to -91
   Plan, 1 average future   582     3.6  53.8    13,396   22,017  +1,036   +917 to +1,156

It holds less stock and loses more sales. That is the mistake from
:doc:`averages`, now made inside the policy. In an average future nothing goes
wrong, so the planner sees no reason to keep extra stock.

A small example shows how this happens. The numbers are made up. Lemon has four days
of stock, and the line could switch to it now for €800 or wait.

* **In the average future** Lemon lasts just long enough. Waiting costs nothing, so
  the planner waits.
* **In 3 of 10 random futures** Lemon sells faster and runs out, which loses 40
  pallets, or €4,800. On average waiting costs 3 × 4,800 / 10 = €1,440. That is more
  than €800, so the planner switches now.

Both planners calculate correctly. The first one just never sees the bad futures.
A detailed plan isn't a better plan if it leaves out the uncertainty.

Add a safety margin
-------------------

We can keep the single future and make the plan more careful. This is
the *cost function approximation* of :doc:`wind_battery`: a simple plan with a
margin that we tune in the simulation.

The battery planned for less wind than the forecast. The same trick here is to
plan for more demand. The best value we found is 15% more, and it hardly helps:

.. code-block:: text

                          Stock Changes  Lost Cost/week 95th pct vs rule           95% CI
   Rule                     753     2.8  40.5    12,360   20,385
   Plan, 1 average future   582     3.6  53.8    13,396   22,017  +1,036   +917 to +1,156
     15% more demand        632     3.5  49.7    13,224   22,382    +864     +757 to +971

Every drink looks more urgent, so the line changes over more often than the rule
does and still runs out. Larger margins make it worse.

The problem isn't that demand is higher than we think. It's that low stock is
risky, and the plan doesn't know that. So we tell it. Every pallet missing from
the ``safety`` stock costs ``low_stock`` euros a day, but only in the imagined
plant. ``caution`` adds that a change of drink must save a minimum amount.

.. literalinclude:: ../../tutorial/bottling_lookahead.py
   :pyobject: tune_safety_stock

We ran the search three times with different seeds and kept the settings that did
best on another set of quarters: 7.5 days of safety stock at €6 a day per
missing pallet, and at least €700 for a change.

.. code-block:: text

                          Stock Changes  Lost Cost/week 95th pct vs rule           95% CI
   Rule                     753     2.8  40.5    12,360   20,385
     with safety stock      745     2.1  43.2    12,096   20,374    -264     -378 to -151

That's €1,300 a week better than the plain plan, and slightly better than the
rule. It needs only one future for each option, so it is about as quick to
simulate as a rule. A planner can also explain it: *we try to keep a week of
stock, and we don't change drinks for less than €700.*

The *kind* of margin matters. Test more than one before you decide that a simple
plan can't work.

Many random futures
-------------------

Now we leave out the margins and let the planner see the risk itself. It scores
each option by its total cost over many futures.

.. code-block:: text

                          Stock Changes  Lost Cost/week 95th pct vs rule           95% CI
   Plan, 10 futures         683     3.4  40.5    12,369   20,395      +8     -111 to +128
   Plan, 100 futures        645     2.7  38.9    11,370   20,346    -990   -1,098 to -881

With 100 futures the plant holds less stock than under the rule, changes over
about as often and loses slightly fewer sales. ``start`` and ``target`` are
still the values that :doc:`tuning` found for a plant without promotions. We
picked the horizon, the spread and the run lengths by trying a few values on
other quarters, so a proper search might save more.

It also beats the tuned safety stock, by €726 a week (95% CI 619 to 833). A
safety stock is the same every day. The imagined futures show *when* a low stock
is dangerous, for example when two drinks will run out in the same week.

The bad quarters don't improve, though. The 95th percentile stays about the
same. :doc:`recommendation` looks at why, and at what does help.

How many futures?
-----------------

.. figure:: ../static/bottling_futures.svg
   :alt: With 1, 3, 10, 30, 100 and 300 futures the weekly cost is 14,060,
         13,218, 12,369, 11,743, 11,370 and 11,261 euros. The tuned rule costs
         12,360.
   :width: 100%
   :figclass: forecast-plot

   Mean weekly cost by the number of futures behind each decision, on a
   logarithmic scale.

With only a few futures, chance decides. The planner picks the option that got
lucky, and the real plant doesn't repeat that luck. Ten futures only match the
rule. From 30 it wins, and going from 100 to 300 adds little.

More futures cost computing time, which grows in proportion. That matters while
you simulate thousands of decisions. In the real plant there are only a few
a day, so you could afford many more.

What is the forecast worth now?
-------------------------------

We run the planner again with models that always predict mean demand.

.. code-block:: text

                          Stock Changes  Lost Cost/week 95th pct vs rule           95% CI
   Plan, 100 futures        645     2.7  38.9    11,370   20,346    -990   -1,098 to -881
     without the forecast   641     2.7  42.1    11,715   20,049    -646     -753 to -538

The forecast saves the planner about **€344 a week** (95% CI 260 to 428). On
these quarters the same forecast saved the rule €174. A planner can see
that a promotion for Cola will also hurt Lemon, and prepare for it.

The value of a forecast depends on the policy that uses it. If a forecast
doesn't pay, look at the policy before you replace the model.

.. admonition:: The idea to keep
   :class: idea-to-keep

   One detailed plan for the average future loses to a rough look at many futures.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Look-ahead
     - Imagine what could happen after each choice, then take the choice that
       turns out best.
   * - Rollout
     - A look-ahead where a simple rule makes all the later choices.
   * - Horizon
     - How far ahead we look. Here it is 21 days.
   * - Average future
     - One imagined future in which demand is exactly as expected.
   * - Random futures
     - Many imagined futures, each with its own demand. Together they are a
       forecast with a range: they show what is likely and how bad it can get.
   * - Safety stock
     - Extra stock that you keep because demand may be higher than expected.

What you learned
----------------

* A policy can simulate its options before it chooses, starting from the real
  state each time.
* One average future gives confident, fragile plans.
* A tuned margin repairs much of that at almost no cost. Try it before anything
  more complex, and price the risk instead of inflating the forecast.
* Many random futures can do better still, because they show when the risk is high.
* Compare all options in the same futures, and use enough of them.
* Let a simple, tested rule finish each imagined future.
* The imagined plant is a model too. Test it, and compare the planner with a
  simple rule in the full simulation.

Where next
----------

Planning ahead has a price. The policy runs 1,600 small simulations for
every decision, and it is harder to explain on the shop floor than "make what runs
out first". :doc:`learned_value` runs those simulations beforehand and lets a
model remember the answers.

The plan with a safety stock avoids most of that work. Before you settle for it,
see how it does in the test of :doc:`stress_test`.

* :doc:`../concepts/compiled_code` lists what compiled methods and helpers can do.
* :doc:`../guides/comparing` explains comparisons on the same random inputs.
