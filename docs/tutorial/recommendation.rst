14. Stress-test, choose and prove a policy
==========================================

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

.. rubric:: Key ideas

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Stress test
     - Run the policies in conditions they weren't made for, to see what
       breaks.
   * - Break-even point
     - How often something may go wrong before a better policy stops paying.
   * - Guard
     - A simple check that catches bad input before the policy uses it.
   * - CVaR
     - The average cost of the worst cases, here the worst 10% of quarters.
   * - Fallback
     - The simpler policy you return to when something is wrong.
   * - Frontier
     - The policies where you can't lower one cost without raising another.
   * - Backtest
     - Replaying the past to see what a policy would have cost.
   * - Override
     - A person makes another choice than the policy suggests.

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

   Demand lost, %            Cola   Lemon  Orange   Tonic  Ginger
   Rule                       1.8     6.6    11.7    14.8    17.6
   Safety                     3.4     7.5    10.3    13.3    16.7
   Planner                    4.9     4.3     7.7    13.4    16.6
   Network                    4.3     4.0     8.2    14.1    17.2
   Guarded                    4.2     4.0     8.2    14.3    17.2

The network loses more Cola than the rule and less of most other drinks. For
the total that is a good trade. If Cola goes to your most important customer, it
may not be. Show this table to sales before the policy goes live.

What about the bad quarters?
----------------------------

So far we compared average costs. But one terrible quarter can hurt a company
more than a good average helps it. A common measure for this is the
**CVaR** (conditional value at risk). Ours is the average cost of the worst 10% of
quarters. The 95th percentile in earlier chapters only says where the bad quarters
begin. CVaR also says how bad they are.

For example, take 20 quarters. In 18 of them the cost is at most €21,000 a week, and
the two worst cost €22,000 and €30,000. The worst 10% are those two quarters, so the
CVaR is their average: €26,000.

.. literalinclude:: ../../tutorial/bottling_stress.py
   :pyobject: tail_costs

It returns one value for each quarter, and their mean is the CVaR. So we can
compare two policies as before. The optimizer from :doc:`tuning` can use it too:

.. code-block:: python

   def objective(results):
       costs = results[plant].cost.values
       return costs + weight * tail_costs(costs)

   cb.Optimization(plant, minimize=objective, ...)

``weight`` says how much you care about the bad quarters. For the rule there are
only two settings, so we simulated 80 combinations once and picked the best for
several weights.

A tail needs many more runs than a mean, because only one quarter in ten counts.
With 2,000 quarters we couldn't tell whether the guarded network was better or
worse than the rule. This table uses 10,000 new ones and takes about four
minutes. It leaves out the planner, which would need much longer.

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.bottling_stress --bad-quarters

.. code-block:: text

   Cost per week               Mean    CVaR       CVaR vs rule, 95% CI
   Rule                      12,546  22,839
   Safety                    12,272  23,388    +549       +444 to +654
   Guarded                   11,161  22,788     -50        -167 to +66
   Rule 7/12, weight 0       12,564  22,991    +153        +98 to +208
   Rule 9/14, weight 1       12,725  22,665    -174       -245 to -103
   Rule 9/14, weight 4       12,725  22,665    -174       -245 to -103
   Rule, fast changes        11,928  21,407  -1,431   -1,496 to -1,367
   Guarded, fast changes     10,200  20,365  -2,473   -2,585 to -2,362

``Rule 9/14`` starts a drink at 9 days of stock and fills it to 14.

**The savings come from ordinary quarters.** The guarded network is €1,385 a week
cheaper on average, but in the bad quarters it's about as expensive as the rule.
The safety stock plan is worse there.

**Tuning for the tail buys little.** With a weight of 1 the rule holds more stock.
That saves €174 a week in the bad quarters, less than 1%, and costs €179 a week
on average. A weight of 4 picks the same settings.

**The bad quarters are the same for everyone.** Of the rule's worst quarters, 86%
are also among the worst for the guarded network. The line can't keep up in them:
the rule loses 143 pallets a week, against 31 in the other quarters. Choosing the
next drink more cleverly hardly changes that.

**A faster line does help.** The last two rows halve the changeover time. The bad
quarters become €1,431 a week cheaper with the rule. With the guarded network they
are €2,473 cheaper than with today's rule. On average, faster changeovers save
€618 a week with the rule and €961 with the network. Compare that with what they
would cost.

**You have to choose what matters more.** The guarded network beats the safety stock plan
on both the average and the bad quarters, so nobody should pick that plan. Between the
network and ``Rule 9/14`` it isn't so simple. In our runs the network costs €1,564 a
week less on average, and the rule costs €123 less in the bad quarters. Policies like
these form a **frontier**: to improve one number you have to give up some of the other.

The simulation finds the frontier. It can't pick the point on it. How much risk the
company can bear is a decision for its leaders, and it should be written down. Here the
choice is easy, because the network gives up so little.

If every policy fails in the same quarters, stop tuning the policy and look at the
capacity. In other problems the tail does change the decision, so measure
it before you decide that the average is enough.

.. warning::

   Our first search for the safety stock plan seemed to show a bargain: €823 less
   CVaR for €108 more on average. But it had stopped too early. The settings
   from :doc:`lookahead` reach almost the same CVaR and cost €575 a week less on
   average. Before you pay for protection, check that the starting point was well
   tuned.

What if the prices are wrong?
-----------------------------

The €120 for a lost pallet and the €800 for a changeover are estimates. The
simulations already recorded stock, lost sales and changeovers, so we can score
them again with other prices without running anything.

.. literalinclude:: ../../tutorial/bottling_stress.py
   :pyobject: score

.. code-block:: text

   Other prices              Rule  Safety Planner Network Guarded
   Lost sale €40            9,168   8,701   8,336   7,971   7,995
   Lost sale €300          20,438  20,860  19,472  18,811  18,808
   Changeover €200         10,989  11,177  10,102   9,868   9,888
   Changeover €2,000       15,928  14,973  15,083  14,184  14,190

At all four prices the network beats the planner and the planner beats the rule,
so there is no need to argue about the exact numbers first. The safety stock plan
is less steady: when a lost sale costs €300, it is worse than the rule. The
policies weren't tuned for these prices, so each could do better than shown.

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
   * - Does it protect us in a bad quarter?
     - No. It does about as well as the rule there. Faster changeovers would help.
   * - How do we start?
     - Run the plant with the rule. Let the network make its choices next to it for
       a few weeks. The next section shows the steps.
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
may not be worth it.

The plan with a safety stock looks like a good compromise, but we would choose the
rule before it. It saves only about €200 a week, and does worse in bad quarters,
when demand halves and when the forecast fails. A guard and a safety stock
that follows demand might fix some of that. We haven't tested them.

The simulation doesn't make that choice for you. It tells
you what each choice costs.

Prove it in the real plant
--------------------------

So far, everything is true *in the simulation*. Before a company relies on the policy, it
needs stronger evidence. Collect it step by step. Each step costs more and answers a
doubt that the one before leaves open.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38
   :class: input-choices

   * - Step
     - What it shows
     - What it can't show
   * - 1. **Backtest**: replay last year with the new policy
     - Better decisions were possible with the data you had
     - How it does in a year unlike the last one
   * - 2. **Simulation**: thousands of possible quarters
     - How it does in good, normal and bad quarters
     - Anything the model gets wrong
   * - 3. **Parallel run**: the policy advises, people still decide
     - It works with live data, and people can tell you what it misses
     - What its choices would really have led to
   * - 4. **Live trial**: some plants use it, others don't, chosen at random
     - The policy *caused* the saving
     - That the saving will last

**First check the simulation.** Give it the decisions that the plant really made, and
compare the results with what really happened. For each week, take the range that holds
80% of the simulated costs. About 8 in 10 real weeks should fall inside it. If only half
do, the model is too sure of itself, and so are its comparisons. It helps when
someone other than the author of the policy does this check.

**Three mistakes make a backtest look too good:**

* You use sales as demand, so the lost orders are missing (:doc:`forecast_policy`).
* The policy sees something that wasn't known yet, such as a corrected forecast.
* You pick a quiet period. Choose the dates before you see any results, and include a bad
  season.

If a backtest shows a huge saving, look for one of these first.

**Then plan the trial with the simulation.** Many companies switch, and compare this
quarter with the last one. Our plant shows how risky that is:

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.bottling_stress --pilot

.. code-block:: text

   Compare                  New policy looks better  Quarters needed
   The same quarters                            86%                8
   Different quarters                           67%              191 each

The guarded network really is cheaper here. Still, if you compare one quarter of the
rule with one *other* quarter of the network, the network looks worse **one time in
three**. Demand changes more between quarters than the policy does. You would need about
191 quarters of each to be reasonably sure.

In the simulation we can run both policies through the same quarters, and then 8 are
enough. In the real world that is impossible, but we can come closer:

* With many plants or warehouses, pick at random which ones switch. A strike or a hot
  summer then hits both groups.
* Don't give half the drinks to each policy. They share one line, so one policy would
  take time from the other.
* With a single plant, a live trial can't settle it soon. Rely on the first three steps,
  and keep comparing the real cost with what the simulation expected.

Agree beforehand which result means *stop*, *go on testing* or *switch everywhere*. If
you decide that afterwards, every result looks like a success.

Keep it working
---------------

Policies rarely fail with a bang. People stop trusting them, and the old spreadsheet
comes back. These signs show it early:

.. list-table::
   :header-rows: 1
   :widths: 36 64
   :class: input-choices

   * - What to watch
     - What it tells you
   * - Real cost against expected cost
     - If they drift apart, the prices or the model are out of date.
   * - Saving against the simple rule
     - Near zero? Then go back to the rule. It is easier to look after.
   * - Overrides in normal weeks
     - Should become fewer. If not, people don't trust the policy, or it misses
       something.
   * - Overrides in unusual weeks
     - Should *not* disappear. People know things that the data don't.
   * - Private spreadsheets still in use
     - Each one is a decision that the policy doesn't really make.

**Learn from overrides.** Planners must be able to overrule the policy. Ask for three
things only: what they chose, the reason, and what they expect to happen. For example:

   *Make Lemon instead of Cola. A supermarket chain opens eight shops on Monday. We expect
   60 extra pallets.*

Afterwards, check who was right. If the same reason keeps being right, it isn't an
exception. It is an input that the model is missing, so add the calendar of shop
openings. If a reason keeps being wrong, talk about it.

**Give every part an owner.** "The model said so" is not an answer.

.. list-table::
   :header-rows: 1
   :widths: 36 64
   :class: input-choices

   * - Who
     - Answers for
   * - Finance, with sales
     - The prices of too much and too little. Review them every quarter.
   * - Leadership
     - The objective, and how much risk to take.
   * - Planners
     - Unusual situations, and their overrides.
   * - Analysts
     - The forecast, the policy and the simulation: are they still right?

In a small company one person may do several of these jobs. What counts is that somebody
does each of them.

What you learned
----------------

* Test policies on a plant they weren't made for, without telling them.
* Break the data as well as the plant. Here the data mattered more.
* Look at the worst quarters as well as the average. If every policy fails in the
  same ones, the plant needs something other than a better policy.
* Turn an unknown chance into a break-even point that people can judge.
* A test is worth its price when the result could change your decision.
* Guard the inputs of a learned policy, and measure what the guard costs.
* A recommendation says what to do, what it is worth and when to change your mind.
* Don't judge a policy by comparing two different quarters. Use the same quarters in
  the simulation, and a random split in the real world.
* Record overrides and check them. They show what the model is missing.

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
* Adam DeJans Jr. and John Brandon Elam, `The Decision Factory papers
  <https://thedecisionfactory.com/#papers>`_: six short papers on pricing mistakes,
  judging forecasts, and proving and running a policy. The sections on tests, evidence
  and overrides in this chapter build on papers 4 to 6. Their novel with the same name
  tells the story of a team that learns to work this way.
