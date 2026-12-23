23. Stress-test a policy and guard it
=====================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** What happens to a good policy when the world changes?

   **You will learn to**

   * test policies in conditions they weren't made for
   * turn an unknown risk into a question that people can answer
   * catch bad data before a policy acts on them

   **Builds on** :doc:`learned_value`.

   **Try it.** :download:`pilot.ipynb <../../tutorial/pilot.ipynb>` · :doc:`Setup <notebooks>`

We have four policies for the bottling plant. The rule is the simplest. The plan
with a safety stock, the planner with 100 futures and the network are each
cheaper than the one before. That comparison assumed that the plant
stays as it is and that the data are right.

Before we recommend one, we break those assumptions. The result surprised us.
The network copes with almost every change to the **plant**, but a failed
**forecast** costs up to €11,598 a week more than the rule. A few lines of code
fix that.

The script is :download:`tutorial/bottling_stress.py <../../tutorial/bottling_stress.py>`.
It runs in about four minutes and needs the ``sklearn`` and ``optimize`` extras.

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.bottling_stress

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

   Cost per week             Rule  Safety Planner Network Guarded  Guarded vs rule, 95% CI
   As expected             12,636  12,442  11,762  11,307  11,322  -1,313 -1,508 to -1,118
   Demand 20% higher       22,071  22,175  22,118  21,850  21,824    -247      -548 to +54
   Demand halved            8,419  10,356   8,218   7,045   7,236  -1,183 -1,269 to -1,097
   Cola down, Tonic up     13,404  13,243  12,042  10,814  11,485  -1,918 -2,110 to -1,726
   Repairs twice as long   14,571  14,381  13,840  13,484  13,537  -1,034   -1,267 to -802
   Changeovers x2          14,377  14,518  14,507  14,052  14,180    -197      -461 to +67
   Changeovers x3          16,485  16,897  18,111  17,766  17,605  +1,121   +801 to +1,440
   Calendar 2 weeks off    12,636  13,422  12,370  12,062  11,901    -734     -918 to -550
   Forecast stuck low      12,636  15,558  16,089  24,234  11,676    -960   -1,139 to -781
   Forecast stuck high     12,636  16,494  35,911  20,891  11,676    -960   -1,139 to -781

``Guarded`` is explained below. ``Safety`` is the plan with a
safety stock from :doc:`lookahead`. Look at the first four columns first.

.. figure:: ../static/bottling_stress.svg
   :alt: Change in weekly cost against the rule for four policies in ten
         conditions. Most changes are small. A stuck forecast adds between 2,922
         and 23,275 euros for every policy that uses it, but not with a guard.
   :width: 100%
   :figclass: forecast-plot

   Change in weekly cost against the rule in each condition. Left of the line is
   cheaper than the rule.

**When the plant changes,** costs move for everyone, but the order mostly stays
the same. We expected the network to fail here, and it didn't. It decides from
the current stock, so when a drink sells faster than planned, it sees the
stock fall.

There are three limits. With 20% more demand the line can't keep up, and no
policy can do much about that: the plant needs capacity, not a better policy.
With changeovers three times as long, the rule becomes the cheapest. The other
policies still change drinks as if it were quick. And when demand halves, the
safety stock plan costs €1,937 a week more than the rule. Its safety stock was
set for the old demand, so it holds 1,315 pallets where the rule holds 929.

**When the forecast fails,** the order turns around. The rule never uses the
forecast, so nothing happens to it. The other three believe it completely. The
safety stock softens the blow, but that plan still costs about €3,000 to €4,000
a week more than the rule.

How often may it fail?
----------------------

The network saves €1,329 a week when all is well and costs €11,598 more than
the rule while the forecast is stuck low. It only pays if the feed is broken
less than 1,329 / (1,329 + 11,598), or **about 10% of the time**. To check this, take
100 weeks. In 90 good weeks we gain 90 × 1,329 = €119,610. In 10 bad weeks we lose
10 × 11,598 = €115,980. The two nearly cancel out. For the planner and a forecast
stuck high, the limit is under 4%.

This is a good question to take to a meeting. Nobody knows the exact chance of a
failure, but people can often say whether it is above or below 10%.

What is it worth to find out?
-----------------------------

Suppose they can't say. Half the team thinks the feed fails 2% of the time, the other
half says 30%, and both seem equally likely. (We made up these two numbers.) We can
switch now, keep the rule, or watch the feed for a while first.

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20
   :class: input-choices

   * - Saving per week
     - Fails 2%
     - Fails 30%
     - Average
   * - Switch now
     - €1,070
     - -€2,549
     - -€739
   * - Keep the rule
     - €0
     - €0
     - €0
   * - Watch first, then choose
     - €1,070
     - €0
     - **€535**

Without more information we should keep the rule. But if we first find out which half of
the team is right, we switch only when it pays. That is worth €535 a week on average, for
as long as the policy is used. The test pays because **a bad result costs nothing more:
we simply keep the rule**.

The same reasoning works for a new promotion or a new supplier. Ask which uncertainty
could change your decision, and what it would cost to remove it. If no answer would
change the decision, skip the test.

What you try decides what you learn
-----------------------------------

There is a trap in "keep the rule". While the plant runs on the rule, we never see what the network
would have saved. So we have no reason to change, and next year we keep the rule again. The choice
that looks safe can stay in place forever, because nothing shows that it is the wrong one.

So a decision has two results: what it earns today, and what it teaches you for next time.
Choosing what looks best now is called *exploiting*. Trying something to learn about it is called
*exploring*. What you believe, and how sure you are, belongs to the state just like the stock does.

Three questions tell you whether a try is worth it:

* **Will you decide again?** The longer you can use what you learn, the more a try may cost.
* **Could the result change your mind?** If not, it teaches you nothing useful.
* **Can you afford a bad result?** If not, try it small, or in the simulation first.

Powell calls policies that choose their tries this way *learning policies*. We don't build one here.
:doc:`proving` shows the simplest version: a live trial in some of the plants.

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

.. admonition:: The idea to keep
   :class: idea-to-keep

   Break it yourself before reality does.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Stress test
     - Run the policies in conditions they weren't made for, to see what breaks.
   * - Break-even point
     - How often something may go wrong before a better policy stops paying.
   * - Guard
     - A simple check that catches bad input before the policy uses it.
   * - Exploring
     - Trying an option to learn about it, not only for what it earns today.

What you learned
----------------

* Test policies on a plant they weren't made for, without telling them.
* Break the data as well as the plant. Here the data mattered more.
* If nothing breaks, your list of conditions was too kind.
* Turn an unknown chance into a break-even point that people can judge.
* A test is worth its price when the result could change your decision.
* What you never try, you never learn. Count what a try teaches you, not only what it earns.
* Guard the inputs of a learned policy, and measure what the guard costs.

Where next
----------

The network with a guard now survives everything on our list except very slow changeovers. That
makes it a strong candidate, but not yet the winner. An average hides who pays for it, and how
bad a bad quarter gets. :doc:`recommendation` looks behind the average and makes the choice.
