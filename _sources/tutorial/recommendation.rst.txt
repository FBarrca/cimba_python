21. Weigh the risks and choose a policy
=======================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** Everyone has seen the averages. What else should they know before they choose?

   **You will learn to**

   * find out who pays for a saving
   * measure how bad the bad quarters are
   * turn a recommendation into a fallback the shift lead can use

   **Builds on** :doc:`stress_test`.

   **Try it.** :download:`pilot.ipynb <../../tutorial/pilot.ipynb>` · :doc:`Setup <notebooks>`

On average the network with a guard costs €1,313 a week less than the rule. It would be easy to
stop here and put that number on a slide.

But somebody in the meeting will ask: *which customers get less? What happens in a really bad
quarter? And what if your €120 is wrong?* These are good questions, and a mean can't answer them.
In this chapter we answer all three. Then we write the recommendation.

The numbers come from :download:`tutorial/bottling_stress.py <../../tutorial/bottling_stress.py>`,
the script of the last chapter.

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

.. figure:: ../static/frontier.svg
   :alt: Average cost against the cost of the worst quarters. The network with a guard
         and the rule 9/14 lie at the lower left edge. The safety stock plan and the
         tuned rule lie above it.
   :width: 100%
   :figclass: forecast-plot

   Further left is cheaper on average, and lower is cheaper in bad quarters. The two
   blue policies form the frontier. The safety stock plan loses on both counts.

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
       a few weeks. :doc:`proving` shows the steps.
   * - When do we go back to the rule?
     - When the average changeover takes more than ten hours. Agree on the
       measurement window before the pilot.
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

Rehearse the handoff
--------------------

A changeover was supposed to take five hours. Yesterday one took thirteen.
Should the shift lead switch back to the rule?

The stress test changed the **mean** duration. At ten hours the interval for
the cost difference included zero. At fifteen the guarded network cost about
€1,121 more per week than the rule. We didn't test every point in between.
Ten hours is a cautious trigger for this pilot, not a proven break-even point.

Here is one way to put that choice into practice. For the exercise, review
the last eight completed changeovers at each shift handoff. Try this on
historical logs before adopting it. A short window can trigger false alarms.

.. code-block:: python

   hours = [6, 8, 7, 9, 10, 7, 8, 13]
   mean_hours = sum(hours) / len(hours)
   print(mean_hours, "use rule" if mean_hours > 10 else "keep guarded network")

The mean is 8.5 hours. Keep the network. Now replace the first two readings
with 15 and 16. The mean rises to 10.625 hours. What happens next?

#. **At handoff**, the shift lead switches to the tuned rule for the next
   decision. Log the eight durations, the policy version, the recommendation
   and the action taken. Keep the rule in place pending review.
#. **After the shift**, maintenance checks the cause of the delay. The analyst
   adds the actual changeover times and lost orders by drink to the record.
   Only the action taken has an observed outcome.
#. **Before restarting**, the analyst reruns both policies on the same demand
   scenarios with the revised changeover times. Sales checks the Cola losses
   and the plant manager decides whether to resume the network. Record that
   decision and its evidence alongside the original alert.

.. admonition:: The idea to keep
   :class: idea-to-keep

   The simulation shows what each choice costs. People decide which price to pay.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - CVaR
     - The average cost of the worst cases, here the worst 10% of quarters.
   * - Frontier
     - The policies where you can't lower one cost without raising another.
   * - Fallback
     - The simpler policy you return to when something is wrong.

What you learned
----------------

* Show who gets less, not only how much is saved.
* Look at the worst quarters as well as the average. If every policy fails in the
  same ones, the plant needs something other than a better policy.
* Try other prices before people argue about them. Often the choice stays the same.
* A recommendation says what to do, what it is worth and when to change your mind.

Where next
----------

The recommendation is only as good as the simulation behind it. :doc:`proving` shows
how to check it, how to prove the saving in the real plant, and how to keep the policy
working afterwards.
