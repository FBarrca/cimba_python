22. Train a neural network to decide
====================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** Can a model remember what good decisions look like?

   **You will learn to**

   * train a network on simulated costs
   * collect the situations that really occur
   * test an explanation before you believe it

   **Builds on** :doc:`lookahead`.

The planner in :doc:`lookahead` runs 1,600 small simulations for every decision,
then forgets them. The next time the plant is in a similar state, it starts
from nothing.

In this chapter we run those simulations beforehand, for thousands of plant
states, and train a neural network on the answers. The policy then only asks
the network. It decides about **60 times faster** and costs **€385 a week less**
than the planner that taught it.

We didn't expect the second part. We'll test one explanation and find that it's
wrong, which is a useful habit with any learned policy.

The script is :download:`tutorial/bottling_value.py <../../tutorial/bottling_value.py>`.
It runs in about three minutes and needs the ``sklearn`` and ``optimize`` extras.

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.bottling_value

What the network learns
-----------------------

The network sees what the planner sees:

* days of stock for each drink
* the forecast for each drink
* which drink the line is set up for

It returns 16 numbers, one per option: how much worse is this option than the
best one? In the terms of :doc:`sequential_decisions` this is a *value function
approximation*. We don't store a plan or a rule. We store an estimate of what
each choice will cost later.

For example, for a plant with little Lemon the answers could look like this. The
numbers are made up:

.. list-table::
   :header-rows: 1
   :widths: 40 60
   :class: input-choices

   * - Option
     - Extra cost over the next 21 days
   * - Lemon, normal run
     - €0 (the best option)
   * - Lemon, short run
     - €300
   * - Continue with Cola
     - €1,900
   * - Wait
     - €2,600

The policy picks the option with the lowest number. That is all it does while the
plant runs. The hard work of looking ahead was done during training.

``option_costs`` computes the training answers with the ``imagine`` function of
the last chapter. It needs no plant, so it can use all processor cores.

.. literalinclude:: ../../tutorial/bottling_value.py
   :pyobject: option_costs

The network is a standard one from scikit-learn, with two layers of 64 units.

.. literalinclude:: ../../tutorial/bottling_value.py
   :pyobject: train

We subtract the best cost in each state, because the policy only needs the
differences. We also cap them at €6,000. Whether a bad option costs €10,000 or
€50,000 too much makes no difference, and without the cap the network would
spend its effort on those numbers.

Ask the network
---------------

The policy replaces ``PlanAhead`` and changes only how the costs are found.

.. literalinclude:: ../../tutorial/bottling_value.py
   :pyobject: LearnedValue

``predict_into`` writes all 16 predictions into ``score`` with one request.

Learn from the right states
---------------------------

Which states should we train on? At first we don't know which ones the plant
will visit, so we make up 8,000 random ones. Many of them are unrealistic, such
as four drinks being empty at once.

After that we can do better. Someone who learns to drive on an empty car park still has
to practise on the roads they will really use. So we run the plant with the first
network and record every state in which it had to choose. With ``record=True`` the results keep the
features of each request:

.. literalinclude:: ../../tutorial/bottling_value.py
   :pyobject: visited_states

We compute the true answers for those states, add them to the training data and
train again. A better network leads the plant to different states, so we repeat
this three times.

.. literalinclude:: ../../tutorial/bottling_value.py
   :pyobject: learn

Compare them
------------

Every policy runs on the same 500 quarters as in the last chapter. No training
state comes from them. ``Seconds`` is the time to simulate all 500 on a machine
with four cores.

.. code-block:: text

                          Stock Changes  Lost Cost/week vs plan           95% CI Seconds
   Plan, 100 futures        645     2.7  38.9    11,370                             36.6
     switch for €400        644     2.2  42.0    11,304     -66      -153 to +21    46.4
   Rule                     753     2.8  40.5    12,360    +990   +881 to +1,098     0.5
   Learned, 8,000 states    734     2.3  36.8    11,359     -12      -115 to +92     0.6
   Learned, 16,000 states   686     2.3  36.6    11,034    -336     -424 to -248     0.6
   Learned, 24,000 states   654     2.4  38.6    11,111    -260     -357 to -162     0.6
   Learned, 32,000 states   636     2.4  38.6    10,986    -385     -476 to -293     0.6

The first network already matches the planner, without having seen the real
plant. Learning from visited states makes it better, mostly in the first round.
The later rounds differ by about as much as you get from training with another
random seed, so don't read much into their order.

Training takes about a minute. After that, 500 quarters take less than a second
instead of 37. That matters when you want to tune the plant around the policy,
or test it under many conditions.

Why is it better than its teacher?
----------------------------------

The network learned from the planner's own estimates. How can it do better?

An obvious answer is accuracy. Each estimate from 100 futures contains some
luck, and a network trained on thousands of them averages it out. We can check
that. We take 1,500 states, estimate each option again with 1,000 other futures
and see how far each policy's choice is from the best one.

.. code-block:: text

                        Keeps the drink  Imagined mistake
   Plan, 100 futures                36%                72
   Learned                          66%               184

The network's choices are *less* accurate. Its average mistake is more than
twice the planner's. So that explanation is wrong.

These mistakes are measured in the imagined plant, though, and that is not the
real one. It has no single orders and no random line stops, and it assumes that
the simple rule takes over after one run. Being closer to the best imagined
option doesn't have to be better in the real plant.

The table shows another difference. The network continues with the same drink
far more often. Maybe the planner changes over for gains that are too small to
be real. We tested that too: ``switch for €400`` is a planner that changes drinks
only when it expects to save at least €400. It saves €66 a week, and the interval
includes zero. At best that explains a small part.

This picture does show how the two differ.

.. figure:: ../static/bottling_choices.svg
   :alt: Two maps of the next drink by days of Cola and Lemon in stock. The
         planner's map is speckled. The learned map has a few connected regions.
   :width: 100%
   :figclass: forecast-plot

   The choice in 784 states that differ only in Cola and Lemon. The other three
   drinks have eight days of stock.

In the upper right, where no drink is urgent, the planner's choice changes
between almost identical states. Several options cost nearly the same there, and
luck picks one. The network gives similar states similar answers, so the plant
follows a steadier course. That may be what helps, but we haven't proved it.

The map also shows a doubtful choice. With 13 days of Cola and only three of
Lemon, the network waits, while the planner makes Lemon.

We do know that the network is cheaper in the full simulation, on quarters
it never saw. That is the test that counts. Without an explanation, though, be
careful about using it anywhere else.

When not to use it
------------------

* **The plant changes.** The network remembers one plant. With faster
  changeovers or a sixth drink, its answers are out of date and it won't tell
  you. The planner only needs the new numbers. :doc:`stress_test` measures how
  much this matters.
* **The state is unusual.** The network also answers for states unlike any in
  its training data, and the answer may be nonsense.
* **People have to trust it.** "Make what runs out first" fits on a sticker. A
  map like the one above helps, but it shows only a small part of the policy.

The score so far
----------------

We have come a long way from the plan in :doc:`averages`. Here is every policy on the same
quarters. The plan costs more here than it did there, because the plant now runs promotions.

.. code-block:: console

   $ uv run --extra sklearn python -m tutorial.bottling_value --scoreboard

.. figure:: ../static/bottling_scoreboard.svg
   :alt: Weekly cost on the same quarters. Plan tuned on averages 23,046 euros, plan
         tuned on real weeks 14,518, rule 12,360, rule and forecast 12,186, plan with
         safety stock 12,096, plan with 100 futures 11,370, learned 10,986.
   :width: 100%
   :figclass: forecast-plot

   Every way to run the line, on the 500 quarters with promotions that chapters 21 and
   22 use.

From top to bottom the cost falls by €12,060 a week, more than half. But look at *where* it falls:

* **Tuning the plan on real weeks** instead of averages saves €8,528.
* **Looking at the stock** before each decision saves another €2,158.
* **Everything after that**, with the forecast, the futures and the network, saves €1,374.

Almost 90% of the gain came from the two simplest steps. The clever methods are worth having:
€1,374 a week is about €70,000 a year. But they come last. If you start with a neural network
and never fix the plan, you are working on the smallest bar.

.. admonition:: The idea to keep
   :class: idea-to-keep

   Do the hard thinking beforehand, and let the policy remember the answers.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Value
     - What a choice will cost from now on, not only today.
   * - Value function approximation (VFA)
     - A model that estimates the value, so you don't have to simulate it each
       time.
   * - Training data
     - Examples to learn from. Here: plant states with the simulated cost of
       each option.
   * - Neural network
     - A flexible model that learns the link between inputs and outputs from
       examples.
   * - Visited states
     - The situations that the plant really gets into when it follows the
       policy.

What you learned
----------------

* A value function moves the computing from the moment of the decision to
  training.
* Train on the states your policy visits, and collect them again as it improves.
* Judge a learned policy in the full simulation, not by its prediction error.
* When a result surprises you, test the explanation before you repeat it.

Where next
----------

We now have a rule, a plan with a safety stock, a planner and a network. Each is
cheaper than the one before and harder to explain. :doc:`stress_test` tests them under stress.

But first we look at a question that none of them can answer: what if you don't know how well an
option works until you try it? That is :doc:`learning`.

* :doc:`../concepts/predictions` covers fitted models as inputs, recording and
  replay.
* :doc:`../guides/custom_sources` shows other kinds of models.
