14. Turn a problem into a policy
================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** What exactly do we decide, and what do we know when we decide?

   **You will learn to**

   * put a price on both kinds of mistake
   * describe a problem in five parts and write each part in PyCimba
   * swap one policy for another without touching the plant

   **Builds on** :doc:`averages`, for the bottling plant.

   **Try it.** :download:`plans.ipynb <../../tutorial/plans.ipynb>` · :doc:`Setup <notebooks>`

The plan in :doc:`averages` was a list of drinks and two numbers, fixed in
advance. But nobody has to decide a whole quarter on day one. Each time a tank
is finished, someone can look at the stock and choose again.

So we look for a **policy**, as in :doc:`sequential_decisions`: a rule that turns what we know
now into a decision. For the warehouse one line of text was enough. The plant is more
complicated, and it is easy to start coding before you know what the question is. This
chapter gives you a way to describe the problem first.

Start from the decision
-----------------------

It is tempting to start with the data or a forecast. **Decision intelligence**
starts at the other end, with four questions for the people who run the plant.

.. list-table::
   :header-rows: 1
   :widths: 40 60
   :class: input-choices

   * - Question
     - Answer for the plant
   * - What do we decide, and how often?
     - Which drink to make next, at startup, after each tank and every
       hour while idle.
   * - What are we trying to achieve?
     - A low weekly cost of storage, lost sales and changeovers.
   * - What can go differently than expected?
     - Orders, demand levels, repairs and cleaning times.
   * - What do we know when we decide?
     - The stock of each drink and what the line is set up for.

The answers tell us what to model and what to leave out. For example, we don't
model who drives the trucks, because it doesn't affect which drink to make.

Put a price on both mistakes
----------------------------

"A low weekly cost" needs prices. We can have too much of a drink or too little, so
each mistake gets one:

.. list-table::
   :header-rows: 1
   :widths: 24 22 24 30
   :class: input-choices

   * - Mistake
     - Price
     - Who knows it
     - Where you see it
   * - Too much stock
     - €1 per pallet per day
     - Finance
     - In the warehouse and in the accounts
   * - Too little stock
     - €120 per lost pallet
     - Sales, with finance
     - Usually **nowhere**: the customer just buys another brand
   * - Too many changeovers
     - €800 each
     - Production
     - In lost hours and cleaning costs

The second row is the dangerous one. No invoice arrives for an order that you lost. If
people only answer for costs they can see, they cut stock, and every report looks good
while customers leave.

So agree on the prices first, and write down who agreed. They don't have to be exact. A
range that finance and sales both accept is better than a perfect number that nobody
uses. :doc:`recommendation` checks whether other prices would change the choice.

The five parts of the model
---------------------------

Remember the loop: look, decide, learn, change. Add a score, and you have the five parts that
Warren Powell uses to describe any sequential decision. Each has a natural place in a PyCimba
model.

.. list-table::
   :header-rows: 1
   :widths: 22 39 39
   :class: input-choices

   * - Part
     - In the plant
     - In PyCimba
   * - **State**: what we know now
     - Stock per drink, the current setup, whether the line is running
     - Entities and plain fields: ``stock``, ``setup``, ``running``
   * - **Decision**: what we choose
     - The next drink, or wait
     - The value returned by ``policy.next_drink()``
   * - **New information**: what we learn afterwards
     - Orders, repairs, cleaning times, this week's demand
     - Inputs: ``gap``, ``size``, ``repair``, ``changeover``, ``trend``
   * - **Transition**: how the state changes
     - Tanks add stock, orders remove it, changeovers take time
     - Processes: ``bottle`` and ``sell``
   * - **Objective**: how we score a policy
     - Mean cost per week over many possible quarters
     - The ``cost`` output, averaged over replications

Keep the second and third row apart. A **decision** is what you control. **New
information** is what you don't. Demand on a hot day is information. A promotion is a
decision, even if another department makes it. In our plant marketing has already made
it, so we treat the calendar as given.

In many textbooks the transition is one equation. Here it is the whole
simulation. That is what a simulator adds: orders keep arriving during a
changeover, and a repair delays every drink behind it, without us having to
write a formula for it. See :doc:`../concepts/des_and_dts` for how to
choose between a process model and a fixed-step update.

Where does the uncertainty come from?
-------------------------------------

The third part, new information, is the one that people most often leave half empty. They add random
demand and stop there. But a decision can go wrong for many reasons. Go through this list for your own
problem:

.. list-table::
   :header-rows: 1
   :widths: 30 42 28
   :class: input-choices

   * - What you can't be sure of
     - In the plant
     - Where we deal with it
   * - **What happens next**
     - Orders arrive at random, and the line stops for repairs.
     - :doc:`averages`
   * - **How conditions drift**
     - Demand stays high or low for weeks.
     - :doc:`averages`
   * - **How good the forecast is**
     - Next week's demand differs from what we predicted.
     - :doc:`forecast_policy`, :doc:`lookahead`
   * - **What the data say**
     - Sales hide the orders that we lost. A data feed gets stuck.
     - :doc:`forecast_policy`, :doc:`stress_test`
   * - **How things work**
     - Nobody knows yet how often the data feed fails.
     - :doc:`stress_test`
   * - **Whether the model is right**
     - Changeovers take longer than we assumed.
     - :doc:`stress_test`, :doc:`proving`
   * - **What we want**
     - Is a lost pallet worth €40 or €300?
     - :doc:`tuning`, :doc:`recommendation`
   * - **Whether people follow the policy**
     - A planner overrides it.
     - :doc:`proving`

You don't have to model all of them. Start with the ones that could change your decision, and
write down which ones you left out.

One decision, step by step
--------------------------

Let's follow the five parts through one choice. The line has just finished a run of
Cola. The rule is simple: make the drink that will run out first.

.. list-table::
   :header-rows: 1
   :widths: 28 14 14 14 14 14
   :class: input-choices

   * -
     - Cola
     - Lemon
     - Orange
     - Tonic
     - Ginger
   * - Pallets now
     - 345
     - 50
     - 90
     - 64
     - 15
   * - Days of stock now
     - 8.6
     - **2.0**
     - 6.0
     - 8.0
     - 3.0
   * - Days of stock nine hours later
     - 8.2
     - 2.4
     - 5.6
     - 7.6
     - 2.6

1. **State.** The stock of each drink, and a line that is set up for Cola.
2. **Decision.** Lemon has the fewest days left, so we make Lemon.
3. **New information.** While the line is busy, orders arrive. We didn't know them when
   we decided. In the table we assume that they are exactly average.
4. **Transition.** Cleaning takes five hours and the first tank four. Lemon gains 20
   pallets, and all five drinks sell for nine hours.
5. **Objective.** The changeover costs €800. Storage and any lost sales are added.

Then we decide again, from the new state. Ginger is now down to 2.6 days. The choice
for Lemon made Ginger more urgent, and that is what makes the decisions
*sequential*. One good choice isn't enough. We need a rule that works out well over
many of them.

A policy is a model with one function
-------------------------------------

The plant holds its policy as a child model and only calls ``next_drink``.
To try another rule, we write another subclass.

.. literalinclude:: ../../tutorial/bottling.py
   :pyobject: Policy

``attached`` runs when the policy is assigned to a plant. It stores a
reference, so the policy can read the plant's state. The fixed sequence from
the last chapter is one such policy. Here is another, with the same two
settings. It asks two questions:

1. Is the drink that we are making still below its target? Then carry on.
2. If not, which drink will run out first? Make that one if it is low enough, or wait.

.. literalinclude:: ../../tutorial/bottling_policies.py
   :pyobject: MostUrgent

Both finish the current run in the same way. They differ in what comes next.
The fixed sequence takes the next drink on the list and waits for it, even if
another drink is about to run out. ``MostUrgent`` looks at all five and makes
the one that will run out first.

.. warning::

   A policy may only use what the plant would know at that moment. The model
   also contains ``trend``, the true demand level this week. A real planner
   never sees it, so a policy that reads it would look better in the
   simulation than it could ever be in the plant.

Exercise: could you replay the decision?
----------------------------------------

Suppose your shift log records the stock of all five drinks and the current
setup. Is that enough to reproduce every choice made by ``MostUrgent``?

Use the table above, but change Cola to 320 pallets. The line is set up for
Cola. Use the defaults of 2.5 days to start a run and 8.5 days to end it.
What does ``next_drink()`` return just after a Cola tank finishes? What if
the same figures come from an hourly check while the line is idle?

**Check your answer.** Cola has 320 / 40 = 8 days of cover. After a tank,
``running`` is true, so the line continues with Cola (index 0) to reach
its target. While idle, it skips that test. Lemon has the least cover at
2 days, below the start threshold, so the line switches to Lemon (index 1).

Add ``running`` to the log. Record it **before** the call, since
``Plant.bottle`` sets it to true for either choice. A log taken just
after the line starts would lose the distinction. Try this test on your
own policy: if two identical records call for different actions, what
did the operator know that the log left out?

Compare the two on the same quarters
------------------------------------

We give both policies the settings that were tuned on averages, and sweep the
``policy`` field.

.. literalinclude:: ../../tutorial/bottling_policies.py
   :pyobject: compare

Each policy faces the same orders, repairs and demand, so the difference
between them comes from their decisions.

.. code-block:: text

                           Stock Changeovers   Lost  Cost/week  95th pct
   Fixed sequence            397         2.6  119.7     19,188    29,238
   Most urgent               454         3.0   42.3     10,654    17,508

Looking at the stock before choosing cuts the cost by **44%**, with the same
line, the same customers and the same two settings.

Where does that come from? Here are four weeks of one quarter, with the same orders and the
same repairs under both policies:

.. figure:: ../static/line_schedule.svg
   :alt: Two charts of what the line makes over four weeks. Under the fixed sequence
         every drink except Tonic is out of stock for days. Under the most urgent rule
         the gaps are few and short.
   :width: 100%
   :figclass: forecast-plot

   Blue: the line makes this drink. Orange: it is out of stock. With the fixed
   sequence a drink was out of stock for 7.5 of the 28 days on average, and with the
   rule for 1.8.

Follow the upper chart from the end of the first week. Ginger is sold out. But on the list Tonic
comes before Ginger, and there is still plenty of Tonic. So the line **stands still for a week**,
next to an empty shelf, until Tonic is low enough to be made. Everyone in the plant can see that
this is wrong. The plan can't, because it never looks.

The rule isn't perfect either. Ginger still runs out in the third week. But after every run,
the line turns to the drink that will run out first.

The four ways to decide, in this plant
--------------------------------------

:doc:`sequential_decisions` introduced four ways to make such a decision. This is what they
look like for the line:

.. list-table::
   :header-rows: 1
   :widths: 34 66
   :class: input-choices

   * - Class
     - For the plant
   * - Simple rule (*policy function approximation*)
     - Make the drink with the least cover. ``MostUrgent`` is one.
   * - Tuned optimization (*cost function approximation*)
     - Score every drink with a formula that has adjustable weights, and make
       the best one.
   * - Look-ahead (*direct lookahead*)
     - Plan the next days with a forecast, make the first tank, then plan again.
   * - Learned value (*value function approximation*)
     - Estimate what each stock position is worth later, and choose the drink
       that leaves the best one.

The next chapters try all four. The tuned optimization first gets its own example,
a battery next to a wind farm, in :doc:`wind_battery`. The same idea returns to
the plant in :doc:`lookahead`.

Start with the simple rule. It is easy to explain on the shop floor, and it
sets the cost that anything more complex has to beat.

.. admonition:: The idea to keep
   :class: idea-to-keep

   Describe the decision before you choose a method.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - State
     - Everything you need to know now to decide and to work out what happens
       next.
   * - New information
     - What you learn after you decided, and can't control.
   * - Transition
     - How the state changes, because of your decision and of what happened.
   * - Objective
     - The number by which you judge a policy.
   * - Cost of a mistake
     - What one pallet too many costs, and what one pallet too few costs. The two are
       rarely the same.

What you learned
----------------

* Describe the decision before the data: what we choose, why, when and with
  what knowledge.
* Put a price on too much and on too little, including the lost sales that no report
  shows.
* Look for uncertainty beyond demand: in the data, the model, the prices and the people.
* State, decision, new information, transition and objective map to fields,
  a policy function, inputs, processes and an output.
* Swap policies by sweeping a child model, and let them use only what would be
  known at the time.

Where next
----------

Both policies still use settings chosen for an average plant. In
:doc:`tuning` we choose them for the real one.
