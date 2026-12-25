22. Prove a policy and keep it working
======================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** It works in the simulation. How do we show that it works in the plant?

   **You will learn to**

   * collect evidence in steps, from past data to a live trial
   * see why comparing two quarters misleads
   * notice early when a policy wears out

   **Builds on** :doc:`recommendation`.

   **Try it.** :download:`pilot.ipynb <../../tutorial/pilot.ipynb>` · :doc:`Setup <notebooks>`

In :doc:`recommendation` we chose the network with a guard. It saves about €1,300 a week
in the simulation. Now somebody has to believe that, and the policy has to keep working
after the first months.

This chapter has no new model. It uses the plant to answer three questions: can we trust
the simulation, how do we prove the saving in the real plant, and what do we watch
afterwards?

The numbers come from :download:`tutorial/bottling_stress.py <../../tutorial/bottling_stress.py>`.

Collect evidence step by step
-----------------------------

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

Check the simulation first
--------------------------

Give it the decisions that the plant really made, and
compare the results with what really happened. For each week, take the range that holds
80% of the simulated costs. About 8 in 10 real weeks should fall inside it. If only half
do, the model is too sure of itself, and so are its comparisons. It helps when
someone other than the author of the policy does this check.

Don't fool yourself with a backtest
-----------------------------------

Three mistakes make a backtest look too good:

* You use sales as demand, so the lost orders are missing (:doc:`forecast_policy`).
* The policy sees something that wasn't known yet, such as a corrected forecast.
* You pick a quiet period. Choose the dates before you see any results, and include a bad
  season.

If a backtest shows a huge saving, look for one of these first.
The optional :doc:`retail/index` capstone works through the first
mistake. A shop can reproduce every recorded sale and still pick
the wrong buyer.

Plan the live trial
-------------------

Many companies switch to a new policy, and compare this quarter with the last one. Our
plant shows how risky that is. The script takes about three minutes:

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

.. figure:: ../static/bottling_trial.svg
   :alt: Two histograms of the weekly saving. In the same quarters the savings are
         close together and mostly above zero. Between different quarters they are
         spread from minus to plus 15,000 euros and a third are below zero.
   :width: 100%
   :figclass: forecast-plot

   4,000 comparisons of each kind. The outer bars include everything beyond. The policy is the same in both pictures. In the
   lower one, the difference between the quarters hides it.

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

Watch for signs of wear
-----------------------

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

Learn from overrides
--------------------

Planners must be able to overrule the policy. Ask for three
things only: what they chose, the reason, and what they expect to happen. For example:

   *Make Lemon instead of Cola. A supermarket chain opens eight shops on Monday. We expect
   60 extra pallets.*

Afterwards, check who was right. If the same reason keeps being right, it isn't an
exception. It is an input that the model is missing, so add the calendar of shop
openings. If a reason keeps being wrong, talk about it.

Give every part an owner
------------------------

"The model said so" is not an answer.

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

.. admonition:: The idea to keep
   :class: idea-to-keep

   A policy needs proof before it starts and an owner after that.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Backtest
     - Replaying the past to see what a policy would have cost.
   * - Parallel run
     - The policy gives advice, but people still make the decisions.
   * - Live trial
     - Some plants, chosen at random, use the policy. The others don't.
   * - Override
     - A person makes another choice than the policy suggests.

What you learned
----------------

* Check the simulation against real weeks before you trust its comparisons.
* Collect evidence in steps: a backtest, the simulation, a parallel run, a live trial.
* Don't judge a policy by comparing two different quarters. Use the same quarters in
  the simulation, and a random split in the real world.
* Agree what counts as success before you see the results.
* Record overrides and check them. They show what the model is missing.
* Give the prices, the objective, the overrides and the models an owner.

Looking back
------------

This book started with one queue and one clerk. In this section we took a plan that looked
good on paper and cost three times as much in the simulation. From there we framed the decision, tuned a
rule, tested what a forecast is worth, planned ahead, trained a network and worked out how
to prove that it helps. The cost of running the line fell by more than half, and most of that came
from the first two steps (:doc:`learned_value` has the score).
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
  judging forecasts, and proving and running a policy. The section on what it is worth
  to find out in :doc:`stress_test` builds on paper 4, and this chapter on papers 4
  to 6. Their novel with the same name
  tells the story of a team that learns to work this way.
