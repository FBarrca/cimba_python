.. _tut_7:

11. Find the best settings with cb.Optimization
===============================================

.. admonition:: In this chapter
   :class: chapter-goals

   **The question.** We picked every setting by hand so far. Can the computer find better ones?

   **You will learn to**

   * mark the settings that may change and say what "better" means
   * search hundreds of settings in parallel
   * report a result that isn't flattered by luck

   **Builds on** :doc:`forecasting`, for the warehouse.

   **Try it.** :download:`optimization.ipynb <../../tutorial/optimization.ipynb>` · :doc:`Setup <notebooks>`

The warehouse in :doc:`forecasting` brings a pallet forward when its stock falls below a
threshold. We tried 0, 40 and 60, and 40 was the cheapest. But why those three? They were
guesses. Maybe 30 is better, or 47.

With one setting you could try them all. With two or more, the number of combinations
explodes. ``cb.Optimization`` searches for you.

Start with one setting
----------------------

For the warehouse we change one line. Where the sweep had three values, a **decision** has a
range:

.. literalinclude:: ../../tutorial/forecasting.py
   :pyobject: tune_threshold

You need two things: a setting that may change, here ``cb.decision(0, 100)``, and a number to
make as small as possible, here the monthly cost. The search does the rest in about ten
seconds.

.. code-block:: pycon

   >>> from tutorial.forecasting import tune_threshold
   >>> threshold, cost = tune_threshold()
   >>> print(threshold, round(cost.mean, 2))
   30 839.89

The best threshold is **30 cases**, not 40. It saves about €17 a month.

.. figure:: ../static/tuning_threshold.svg
   :alt: Monthly cost against the threshold. It falls from 984 euros at 0 to 839 at 30 and
         rises again to 952 at 100. The three values tried by hand, 0, 40 and 60, are marked.
   :width: 100%
   :figclass: forecast-plot

   What every threshold costs, on 100,000 months. We had tried three of them by hand.

The curve explains the answer. With a low threshold we lose sales, and with a high one we pay
for pallets that we didn't need. It is also flat at the bottom: anything from 25 to 35 is
within €5 of the best. That is good news, because it means that a small error in the threshold hardly matters.

The rest of this chapter shows how the search works and how to read its report. We use a store
with *two* settings that depend on each other, so you couldn't find them one at a time.

The script is ``tutorial/policy_optimization.py`` and runs in a few seconds:

.. code-block:: console

   $ uv run python -m tutorial.policy_optimization

The store
---------

The model comes from ``tutorial/policy_comparison.py``. Each day the store
sells what it can from stock; demand it can't meet is lost. Then it asks its
**policy** how much to order. The policy is a model of its own, so we can replace it
without touching the store (see :doc:`../guides/policies`). Orders arrive after a
random lead time of two to five days. Three outputs describe a year of trading: ``mean_stock``,
``orders_per_week`` and ``fill_rate``, the share of demand served.

The policy we will tune waits until the inventory position (stock on hand
plus stock on order) falls to ``minimum``, then orders back up to
``maximum``:

.. literalinclude:: ../../tutorial/policy_comparison.py
   :pyobject: MinMax

Step 1: say what may change
---------------------------

As before, a **decision** replaces a parameter's value with a range of allowed values:

.. literalinclude:: ../../tutorial/policy_optimization.py
   :pyobject: tunable_min_max

The search may choose any ``minimum`` from 0 to 100 and any ``maximum`` from
40 to 250, bounds included. ``step=1.0`` keeps both on whole units. The
field's annotation decides the kind of value: these are ``Param[float]``
fields, so they stay floats; a ``Param[int]`` field would get integers.

Nothing else about the model changes. ``MinMax`` is still an ordinary model
class, and its compiled code is the same.

Step 2: say what "better" means
-------------------------------

More stock protects sales but costs money to hold. Ordering more often keeps
stock low but each order costs something. The **objective** turns that
trade-off into one number per trial:

.. literalinclude:: ../../tutorial/policy_optimization.py
   :pyobject: store_cost

Each unit of average stock costs 1, each weekly order costs 20, and losing
all demand would cost 400. For example, a year with an average stock of 50, one order
a week and 97% of demand served costs 50 + 20 + 400 × 0.03 = 82. In a real study
these weights come from your business.

The objective decides what "best" means. If lost sales were cheaper here, the search
would choose less stock. So agree on these weights before you look at the answer.

The function receives the results of many candidates at once.
``outputs.mean_stock`` is shaped ``(candidates, replications)``, and the
arithmetic keeps that shape, so the function returns a cost **for every
trial**. Don't average it yourself: PyCimba needs the individual trials to
compute confidence intervals and compare candidates fairly.

Step 3: run the search
----------------------

.. literalinclude:: ../../tutorial/policy_optimization.py
   :pyobject: tune

``cb.Optimization`` takes the model and the objective, plus the same run
settings as an experiment. Every candidate runs 32 replications of a year of
trading, after a 30-day warmup.

All candidates use the **same 32 seeds**. Replication 5 of one candidate sees
exactly the demand and lead times that replication 5 of any other candidate
sees. Differences in cost are then caused by the policy settings, not by
luck, which makes the comparison sharp.

``run()`` searches with **differential evolution**. It keeps a population of
candidates (30 here, 15 per decision) and improves it generation by
generation, combining good candidates into new ones. Each generation is
handed to PyCimba's native runner as one batch: 30 candidates × 32
replications = 960 trials, spread over every core. ``evaluations=300`` caps
how many distinct candidates are simulated.

Step 4: read the answer
-----------------------

.. code-block:: python

   policy = tunable_min_max()
   best = tune(policy)

   best[policy.minimum], best[policy.maximum]   # (60.0, 118.0)
   best.estimate                                 # cost and its confidence interval

You read the answer through the decision objects you assigned. Here is what
``main()`` prints for this study:

.. code-block:: text

   MinMax: minimum=60, maximum=118, cost 88.07 (95% CI 87.18 to 88.95)
     searched 254 candidates in 8 generations
     finalists (minimum, maximum, cost, difference from the choice):
         65  120   87.07  +0.38 (-0.54 to +1.29)
         66  121   87.36  +0.67 (-0.23 to +1.57)
         60  129   87.00  +0.31 (-0.79 to +1.40)
         64  119   86.74  +0.05 (-0.85 to +0.95)
         60  118   86.69  chosen

The search stopped on its own after 8 generations, when the population had
converged. Three things happened after it stopped:

1. **Finalists.** The five best candidates were run again, on 128 fresh
   replications they all share, and the cheapest was chosen.
2. **Comparison.** Every other finalist was compared with the choice, trial
   by trial. All five intervals contain zero: on these trials, the five
   settings are statistically tied. Any of them is a good answer, and
   that is worth knowing before arguing about 60 versus 66.
3. **Estimate.** The chosen settings were run once more, on another 128 fresh
   replications. That gives the cost you can quote: **88.07**, with a 95%
   confidence interval from 87.18 to 88.95.

Why not just report 86.69, the choice's cost among the finalists? Because
picking the lowest of several noisy numbers favors the ones that were lucky.
It's like praising the student who scored highest on one exam: part of it was luck,
and the next exam will probably go a bit worse. The estimate comes from trials that
played no part in the choice, so it isn't flattered by that luck. Here it's about 1.4 higher.

To use the answer, write it back into the model:

.. code-block:: python

   best.apply()
   policy.minimum, policy.maximum               # (60.0, 118.0): plain values again

The policy is now an ordinary configured model, ready for any experiment.

Step 5: was MinMax the right policy?
------------------------------------

The search tuned one policy. To choose *between* policies, tune each one,
then compare the tuned versions on fresh trials. ``OrderUpTo`` orders every
day, back up to a single ``level``:

.. literalinclude:: ../../tutorial/policy_optimization.py
   :pyobject: tunable_order_up_to

.. literalinclude:: ../../tutorial/policy_optimization.py
   :pyobject: tune_policies

After ``apply()``, both policies hold their chosen values. ``compare`` puts
them in a model sweep and runs a plain experiment with a new seed:

.. literalinclude:: ../../tutorial/policy_optimization.py
   :pyobject: compare

The objective combines several outputs into a NumPy matrix. Wrap it in
``Samples`` after the run to use the same paired statistics as the optimizer.
During the search, return the whole matrix so the optimizer can match
replications, exclude failures and compute each estimate.

.. code-block:: python

   store, results, optima = tune_policies()
   costs = cb.Samples(store_cost(results, store))
   print(costs.mean())
   difference = costs.compare(a=0, b=1)
   print(difference.difference, difference.confidence_interval(.95))

.. code-block:: text

   Tuned policies on fresh trials:
     MinMax     cost 87.52
     OrderUpTo  cost 185.87
     OrderUpTo - MinMax: +98.36 (95% CI +97.65 to +99.06)

Even at its best level, ``OrderUpTo`` places an order every day, and seven
orders a week cost 140 on their own. Tuned ``MinMax`` is far cheaper, and the
paired interval leaves no doubt. Tuning first and comparing second is the
fair way to judge policies: an untuned policy can lose just because of bad
settings.

Step 6: an integer decision
---------------------------

Decisions work the same way for whole numbers. A call centre pays 20 per
agent and 400 per unit of average waiting time. How many agents should it
employ?

.. literalinclude:: ../../tutorial/policy_optimization.py
   :pyobject: CallCentre

The agents are tokens in a ``Container``: a call takes one while it is being
handled and puts it back afterwards (see ``Caller`` in the script). The start
hook adds ``staff`` tokens, so the number of agents is an ordinary
``Param[int]`` and can be a decision. The cost is computed inside the model,
as an output, so the objective just returns it:

.. literalinclude:: ../../tutorial/policy_optimization.py
   :pyobject: tune_staff

.. code-block:: text

   Call centre: 7 agents, cost 157.85 (95% CI 156.82 to 158.88)

``staff`` is a ``Param[int]``, so the search only proposes whole numbers of
agents. Six agents leave callers waiting too long; eight cost more in wages
than they save.

.. admonition:: The idea to keep
   :class: idea-to-keep

   Search as hard as you like, but judge the winner on trials that it has never
   seen.

Words to remember
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74
   :class: input-choices

   * - Term
     - In plain words
   * - Decision
     - A setting that the search may change, with the values it may take.
   * - Candidate
     - One choice for every decision, such as a minimum of 60 and a maximum of
       118.
   * - Objective
     - The number that says how good a trial was. Here it is a cost, so lower
       is better.
   * - Search
     - Try many candidates, keep the good ones and combine them into new ones.
   * - Fresh trials
     - Simulations that the search never used. They show how good the winner
       really is.

What you learned
----------------

* ``cb.decision(low, high)`` makes a ``Param`` searchable. The field's type
  decides whether values are real, integer or boolean.
* The objective returns a value **per trial**, built from outputs with
  ordinary arithmetic.
* ``cb.Optimization(...).run()`` searches with differential evolution. Every
  candidate shares the same seeds, and each generation runs as one parallel
  batch.
* The reported ``best.estimate`` comes from fresh trials, so it is honest.
  ``best.finalists`` tells you which alternatives are statistically tied.
* ``best.apply()`` writes the answer back. Tune each policy, then compare the
  tuned policies on fresh trials.

Where next
----------

This is the end of the first section. You can build a copy of a system, feed it with data and
forecasts, and find the best settings for it.

Did you notice Step 5? ``MinMax`` with its best settings costs half as much as ``OrderUpTo``
with its best settings. **Which rule you tune matters more than how well you tune it.** So
where do good rules come from? That is what the second section is about. It starts with
:doc:`sequential_decisions`.

* :doc:`../guides/optimizing` covers the practical choices: replications,
  budgets, using every core, failed trials and reproducing a candidate.
* :doc:`../concepts/optimization` explains why the search and the estimate
  use different seeds.
* :doc:`../reference/optimize` lists every option and report field.
