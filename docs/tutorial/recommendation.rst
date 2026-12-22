14. Choosing a policy
=====================

We have three policies for the bottling plant. The rule is simple, the planner
is cheaper and the network is cheapest. That comparison assumed that the plant
stays as it is and that the data are right.

Before we recommend one, we break those assumptions. The result surprised us.
The network copes with almost every change to the **plant**, but a failed
**forecast** costs up to €11,598 a week more than the rule. A few lines of code
fix that.

The script is :download:`tutorial/bottling_stress.py <../../tutorial/bottling_stress.py>`.
It runs in about four minutes and needs the ``sklearn`` and ``optimize`` extras.

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.bottling_stress

.. contents:: In this chapter
   :local:
   :depth: 1

Decide what could go wrong
--------------------------

List the conditions before you look at results, and ask the people who run the
plant to help. Ours come in two groups:

* **The plant changes.** Demand rises, halves or moves between drinks. Repairs or
  changeovers take longer.
* **The data are wrong.** The marketing calendar is two weeks off, or the
  forecast is stuck at one value because a data feed failed.

If nothing breaks, look further. Our first list had smaller changes and no stuck
forecast, and the network won every time. That showed only that the list was too
kind.

.. literalinclude:: ../../tutorial/bottling_stress.py
   :start-at: CONDITIONS = {
   :end-before: def stressed_weeks

The important part is that **nobody tells the policies**. The planner still
imagines the old changeover time, and the network was trained on the old
plant. That is how it goes in practice: the plant changes first, and the model
is updated later.

Every policy faces the same 200 new quarters in every condition.

Run the stress test
-------------------

.. code-block:: text

   Cost per week              Rule  Planner  Network  Guarded     Guarded vs rule, 95% CI
   As expected              12,636   11,762   11,307   11,322   -1,313   -1,508 to -1,118
   Demand 20% higher        22,071   22,118   21,850   21,824     -247        -548 to +54
   Demand halved             8,419    8,218    7,045    7,236   -1,183   -1,269 to -1,097
   Cola down, Tonic up      13,404   12,042   10,814   11,485   -1,918   -2,110 to -1,726
   Repairs twice as long    14,571   13,840   13,484   13,537   -1,034     -1,267 to -802
   Changeovers x2           14,377   14,507   14,052   14,180     -197        -461 to +67
   Changeovers x3           16,485   18,111   17,766   17,605   +1,121     +801 to +1,440
   Calendar 2 weeks off     12,636   12,370   12,062   11,901     -734       -918 to -550
   Forecast stuck low       12,636   16,089   24,234   11,676     -960     -1,139 to -781
   Forecast stuck high      12,636   35,911   20,891   11,676     -960     -1,139 to -781

``Guarded`` is explained below. Look at the first three columns first.

.. figure:: ../static/bottling_stress.svg
   :alt: Change in weekly cost against the rule for three policies in ten
         conditions. Most changes are small. A stuck forecast adds between 3,453
         and 23,275 euros for the planner and the network, but not with a guard.
   :width: 100%
   :figclass: forecast-plot

   Change in weekly cost against the rule in each condition. Left of the line is
   cheaper than the rule.

**When the plant changes,** costs move for everyone, but the order mostly stays
the same. We expected the network to fail here, and it didn't. It decides from
the current stock, so when a drink sells faster than planned, it sees the
stock fall.

There are two limits. With 20% more demand the line can't keep up, and no
policy can do much about that: the plant needs capacity, not a better policy.
With changeovers three times as long, the rule becomes the cheapest. The other
two still change drinks as if it were quick.

**When the forecast fails,** the order turns around. The rule never uses the
forecast, so nothing happens to it. The planner and the network believe it
completely.

How often may it fail?
----------------------

The network saves €1,329 a week when all is well and costs €11,598 more than
the rule while the forecast is stuck low. It only pays if the feed is broken
less than 1,329 / (1,329 + 11,598), or **about 10% of the time**. For the planner
and a forecast stuck high, the limit is under 4%.

This is a good question to take to a meeting. Nobody knows the exact chance of a
failure, but people can often say whether it is above or below 10%.

Add a guard
-----------

A failure this simple is easy to catch. In normal operation nearly all
forecasts are between 0.4 and 2.5 times mean demand. When one is outside that
range, the guarded policy assumes mean demand for that drink.

.. literalinclude:: ../../tutorial/bottling_stress.py
   :pyobject: GuardedValue

In the table, the guarded network is €960 a week cheaper than the rule while the
forecast is stuck, and only €15 more expensive than the network without a guard
when all is well.

The guard isn't free. When Tonic really sells three times as much, it ignores a
forecast that was right and gives up €671 a week. It also can't catch a wrong
forecast that looks normal, such as the calendar that is two weeks off. There
the policy still beats the rule, but by less.

Who pays for it?
----------------

The mean cost hides who runs out. Here is the share of demand that each drink
loses when all is as expected.

.. code-block:: text

   Demand lost, %             Cola    Lemon   Orange    Tonic   Ginger
   Rule                        1.8      6.6     11.7     14.8     17.6
   Planner                     4.9      4.3      7.7     13.4     16.6
   Network                     4.3      4.0      8.2     14.1     17.2
   Guarded                     4.2      4.0      8.2     14.3     17.2

The network loses more Cola than the rule and less of most other drinks. For
the total that is a good trade. If Cola goes to your most important customer, it
may not be. Show this table to sales before the policy goes live.

What if the prices are wrong?
-----------------------------

The €120 for a lost pallet and the €800 for a changeover are estimates. The
simulations already recorded stock, lost sales and changeovers, so we can score
them again with other prices without running anything.

.. literalinclude:: ../../tutorial/bottling_stress.py
   :pyobject: score

.. code-block:: text

   Other prices               Rule  Planner  Network  Guarded
   Lost sale €40             9,168    8,336    7,971    7,995
   Lost sale €300           20,438   19,472   18,811   18,808
   Changeover €200          10,989   10,102    9,868    9,888
   Changeover €2,000        15,928   15,083   14,184   14,190

At all four prices the network beats the planner and the planner beats the rule,
so there is no need to argue about the exact numbers first. The policies weren't tuned for these prices, so each could
do better than shown.

The recommendation
------------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Question
     - Answer
   * - What do we recommend?
     - The network with a guard. Keep the rule as the fallback.
   * - What is it worth?
     - About €1,300 a week against the tuned rule (95% CI 1,118 to 1,508).
   * - How do we start?
     - Run the plant with the rule. Let the network make its choices next to it for
       a few weeks, and compare them before you switch.
   * - When do we go back to the rule?
     - When changeovers take more than twice as long as planned.
   * - What do we watch?
     - Changeover times, and how often the guard steps in. If it rejects the same
       forecast day after day, repair the data feed. The guarded network can keep
       running meanwhile.
   * - When do we train again?
     - When a drink is added, or the line speed or changeover time changes for good.
   * - What don't we know?
     - Why the network beats its teacher, and what happens in conditions we didn't
       test.

You may decide differently. The rule captures much of the value, needs no
forecast and fits on a sticker. If nobody can look after a network, €1,300 a week
may not be worth it. The simulation doesn't make that choice for you. It tells
you what each choice costs.

What you learned
----------------

* Test policies on a plant they weren't made for, without telling them.
* Break the data as well as the plant. Here the data mattered more.
* Turn an unknown chance into a break-even point that people can judge.
* Guard the inputs of a learned policy, and measure what the guard costs.
* A recommendation says what to do, what it is worth and when to change your mind.

Looking back
------------

These chapters started with a plan that looked good on paper and cost three
times as much in the simulation. From there we framed the decision, tuned a
rule, tested what a forecast is worth, planned ahead and trained a network.
At every step the simulation answered the same question: *what would happen if
we decided this way?*

To use this on your own problem, begin with :doc:`framing` and a simple rule. Add
the next step only when the simulation shows that it pays.

Further reading
---------------

* Warren B. Powell, `Sequential Decision Analytics and Modeling
  <https://castle.princeton.edu/sda/>`_: the framework behind these chapters,
  taught with examples.
* Adam DeJans Jr. and John Brandon Elam, `The Decision Factory
  <https://thedecisionfactory.com/>`_: a novel about a logistics company that
  learns to replace plans with policies. Their `articles
  <https://bitbros.consulting/insights/>`_ cover safety margins, stable decisions
  and testing policies.
