15. Tune and compare policies
=============================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** Which policy is really better, and by how much?

   **You will learn to**

   * give every policy its best settings before you compare
   * judge the winners on quarters that the search never saw
   * see why a service level is a result and not a goal

   **Builds on** :doc:`framing`.

   **Try it.** :download:`plans.ipynb <../../tutorial/plans.ipynb>` · :doc:`Setup <notebooks>`

In :doc:`framing` we compared two policies for the bottling plant, both with
settings chosen on averages. That isn't a fair contest yet. A rule can look
bad only because its numbers are wrong. Here we tune each policy on the
varying plant, compare them on new quarters, and then ask what faster
changeovers would be worth.

The script is :download:`tutorial/bottling_policies.py <../../tutorial/bottling_policies.py>`.
It takes about half a minute and needs the ``optimize`` extra.

.. code-block:: console

   $ uv run python -m tutorial.bottling_policies

Tune each policy where it will be used
--------------------------------------

We call the same ``tune`` function as in :doc:`averages`. By default it now
uses the scenario with all the variability.

.. code-block:: python

   from tutorial.bottling import FixedSequence, tune
   from tutorial.bottling_policies import MostUrgent

   fixed, urgent = FixedSequence(), MostUrgent()
   tune(fixed)
   tune(urgent)
   print(fixed.start, fixed.target)      # 9.75 12.0
   print(urgent.start, urgent.target)    # 4.5 9.5

Every candidate runs on the same 100 simulated quarters. No setting wins
because it happened to get easier quarters than the others.

On averages, the fixed sequence let stock fall to 2.5 days before starting a
run. Now it starts at 9.75 days, much earlier. The extra stock protects each drink
while it waits for its turn. ``MostUrgent`` needs only 4.5 days, because an urgent drink
goes first.

Compare them on new quarters
----------------------------

The search picked the settings that did best on its own 100 quarters, and part
of that is luck. So we compare the tuned policies on 2,000 quarters it never
saw.

.. code-block:: python

   from tutorial.bottling_policies import compare

   plant, results = compare(fixed, urgent)
   change = results[plant].cost.compare(a=0, b=1)
   print(change.difference, change.confidence_interval(0.95))

.. code-block:: text

                           Stock Changeovers   Lost  Cost/week  95th pct
   Fixed sequence            778         3.6   30.2     11,927    18,024
   Most urgent               570         3.3   26.0      9,735    16,091
   Most urgent minus fixed: -2,192 euros a week (95% CI -2,277 to -2,107)

Tuning on the varying plant saves the fixed sequence about €7,300 a week.
Reacting to stock saves another **€2,192**. ``MostUrgent`` holds 27% less
stock and still loses fewer sales.

The last line of the output is the one to look at. Some quarters are expensive for
both policies, because demand was high. By comparing them within each quarter, we
remove that shared bad luck. What remains is the effect of the policy. The interval
from -2,277 to -2,107 is far from zero, so the saving is real in this model. It
says nothing about whether the model matches your plant.

.. figure:: ../static/bottling_start.svg
   :alt: The most urgent rule has its lowest cost near 4.5 days of cover. The
         fixed sequence has its lowest cost near 10 days, and it is higher.
   :width: 100%
   :figclass: forecast-plot

   Cost for each start level, with every policy's target at its tuned value.
   Bands are 95% confidence intervals.

The figure shows something the best value alone doesn't. Between 4 and 5.5
days, the cost of ``MostUrgent`` barely changes, so the planner can round to
five days without worry. The fixed sequence is steep on the left. If demand
grows and its 10 days of cover become 6, it gets expensive quickly.

Look past the average
---------------------

Lost sales aren't spread evenly. Here is the percentage of demand lost for
each drink.

.. code-block:: text

              Fixed  Urgent
   Cola       1.2   0.7
   Lemon      5.7   4.3
   Orange     8.3   6.6
   Tonic      9.6   9.9
   Ginger     8.5  11.2

``MostUrgent`` is better for the three large drinks and worse for Ginger. The
objective counts every lost pallet the same, so a small drink can suffer
without changing the total much. If Ginger matters to an important customer,
the objective should say so. That is a question for the business, and the
simulation brings it up before the policy goes live.

Why not aim for 98% service?
----------------------------

Many companies don't put a price on a lost sale. They set a target instead, such as
"deliver 98% from stock". We tried 189 settings of ``MostUrgent`` and picked the
cheapest twice: once at a given price, and once among the settings that reach 98%.

.. literalinclude:: ../../tutorial/bottling_policies.py
   :pyobject: service_levels

.. code-block:: console

   $ uv run python -m tutorial.bottling_policies --service-level

.. code-block:: text

   Lost pallet   Best service  Cost/week  Cost at 98%  Extra
   €40                  93.5%      7,296       10,086   +38%
   €120                 96.3%      9,747       11,115   +14%
   €300                 97.7%     13,112       13,430    +2%

If a lost pallet costs €40, the best plan delivers 93.5%. Insisting on 98% costs 38%
more. At €300 the same target is nearly right.

**The right service level is a result, not a goal.** It follows from the prices. One
target for all products is too high for some and too low for others. If somebody gives
you a target, ask what a lost sale costs.

A contract that demands 98% is different. That is a real limit, and the table shows
what it costs you.

What is a faster changeover worth?
----------------------------------

A supplier offers equipment that halves the cleaning time. We bind shorter
changeovers and run ``MostUrgent`` again, leaving the €800 cost of each
changeover as it is.

.. code-block:: text

                           Stock Changeovers   Lost  Cost/week  95th pct
   Old settings              591         3.5   18.9      9,195    14,822
   Retuned                   558         3.6   19.8      9,194    14,671

Lost sales fall by about a quarter and the cost drops from €9,735 to €9,195.
The equipment is worth about **€540 a week**. Tuning again changes the
settings slightly and saves nothing more.

Changing the rule was worth €2,192 a week, four times as much, and needs no
new equipment. Without a simulation it would be easy to buy the equipment
first.

Notice that we asked this *what if* with the same plant, demand and prices that we used
to choose the policy. If every question gets its own spreadsheet, the answers differ
because the assumptions differ. With one model, only the question changes.

Tune in the simulator or on the job?
------------------------------------

We tuned everything in the simulation. You could also do it in the real plant: use one setting for a
while, look at the cost, change it a little and look again. The two are very different.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38
   :class: input-choices

   * -
     - In the simulator
     - On the job
   * - **A bad setting**
     - Costs nothing. Only the final setting counts.
     - Costs real money, so every try counts.
   * - **How much you can try**
     - Hundreds of settings, each on the same 100 quarters.
     - One setting at a time, each in a different quarter.
   * - **What it can miss**
     - Anything that the model gets wrong.
     - Nothing, but good and bad luck hide the effect.

How much does luck hide? With ``MostUrgent``, a start level of 6 days costs about €300 a week more
than 4.5 days. But the weekly cost of a single quarter is easily €3,000 higher or lower than the average.
In the real plant you would need more than a thousand quarters of each to be reasonably sure. So
tune in the simulator, start with those settings, and use the real plant to check the model
(:doc:`proving` shows how).

Sometimes the simulator can't help, because nobody has the numbers that it needs. Then you have
to learn on the job, and choose your tries with care. :doc:`stress_test` comes back to this.

.. admonition:: The idea to keep
   :class: idea-to-keep

   Give every policy its best settings. Then let them face the same quarters.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Tuning
     - Trying many settings of a policy in the simulation and keeping the best.
   * - New quarters
     - Simulated quarters that the search didn't use. They show how good the
       settings really are.
   * - Paired difference
     - The cost of one policy minus the cost of the other in the *same*
       quarter, averaged over all quarters.
   * - 95% confidence interval (95% CI)
     - The range in which the true average difference probably lies. If zero is
       outside it, the difference is unlikely to be luck.
   * - Service level
     - The share of demand that you deliver from stock.

What you learned
----------------

* Tune a policy under the variability it will face, and tune every policy
  before comparing them.
* Judge the winners on simulated quarters that the search didn't use.
* Look at the shape of the cost curve and at who bears the shortages, not only
  at the lowest mean.
* Tune in the simulator, where a bad setting costs nothing. Learn on the job only what the
  simulator can't know.
* Let the service level follow from the price of a lost sale.
* The same model can price an investment, such as faster changeovers.

Where next
----------

``MostUrgent`` measures urgency with *mean* demand. When Lemon sells 40% above
normal for a month, the rule doesn't notice until the stock is low. A forecast
could warn it earlier. :doc:`forecast_policy` tests whether that saves money.

* :doc:`../guides/policies` has more on writing and sweeping policies.
* :doc:`../guides/optimizing` covers search budgets and replications.
* :doc:`../concepts/optimization` explains why the answer is checked on new
  trials.
